#!/usr/bin/env python3
"""
SAURIA ONNX Preprocessor v5
Generates:
  - model_weights.h/.c  - All weight tensors in one place
  - model_convs.h       - All SAURIA convolution functions
  - conv_manifest.json  - Metadata for onnx2c integration

v5 Changes:
  - Generalized group convolution support
  - Unified handling of regular, depthwise, and grouped convolutions
  - Regular convolutions (groups=1): Single SAURIA call
  - Depthwise convolutions (groups=C_in=C_out): Loop over channels
  - Grouped convolutions (1 < groups < C_in): Loop over groups

v4 Changes:
  - Added support for depthwise convolutions (groups == C_in == C_out)
  - Depthwise convs implemented as multiple single-channel convolutions
"""

import onnx
from onnx import numpy_helper, shape_inference
import numpy as np
import json
import argparse
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import re

import numpy as np
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'complex'):
    np.complex = complex
if not hasattr(np, 'bool'):
    np.bool = bool

import sys

sys.path.insert(0, str(Path(__file__).parent / 'sauria_ucd' / 'Python'))

import src.hw_versions as hwv
import src.sauria_lib as slib
import src.config_helper as cfg
import src.data_helper as dh
import src.execution_model as ex


# =============================================================================
# Hardware Constraint Definitions
# =============================================================================
HW_CONFIGS = {'FP16_8x16':0, 'FP16_16x16':0}
@dataclass
class HardwareParams:
    """Hardware parameters for SAURIA accelerator."""
    name: str
    # Systolic array dimensions
    X_dim: int  # Number of PEs in X direction
    Y_dim: int  # Number of PEs in Y direction
    
    # On-chip buffer sizes (in elements, not bytes)
    input_buffer_size: int
    weight_buffer_size: int
    output_buffer_size: int

    # Element widths
    IA_W: int  = 16 # input activation bits
    IB_W: int  = 16 # weight bits
    OC_W: int  = 16 # output/accumulator bits
    
    # Additional constraints
    min_tile_size: int = 1
    channel_alignment: int = 1  # Channels must be multiple of this

    # Predefined hardware configurations

    
    def get_params(version):

        # Get parameters from sauria version
        hw_params = hwv.get_params(version)

        # Translate to HW_CONFIGS
        hw_config = HardwareParams(
            name=version,
            X_dim=hw_params['X'],
            Y_dim=hw_params['Y'],
            input_buffer_size=hw_params['MEMA_N'] * hw_params['MEMA_DEPTH'],
            weight_buffer_size=hw_params['MEMB_N'] * hw_params['MEMB_DEPTH'],
            output_buffer_size=hw_params['MEMC_N'] * hw_params['MEMC_DEPTH'],
        )
        return hw_config


@dataclass
class ConvParams:
    """Convolution parameters extracted from ONNX."""
    name: str
    node_name: str
    
    # Input tensor: [N, C_in, H_in, W_in]
    C_in: int
    H_in: int
    W_in: int
    
    # Weight tensor: [C_out, C_in/groups, Kh, Kw]
    C_out: int
    Kh: int
    Kw: int
    
    # Output tensor: [N, C_out, H_out, W_out]
    H_out: int
    W_out: int
    
    # Conv attributes
    stride_h: int = 1
    stride_w: int = 1
    dilation_h: int = 1
    dilation_w: int = 1
    pad_top: int = 0
    pad_bottom: int = 0
    pad_left: int = 0
    pad_right: int = 0
    groups: int = 1
    
    # Tensor names
    input_tensor: str = ""
    weight_tensor: str = ""
    bias_tensor: Optional[str] = None
    output_tensor: str = ""
    
    # Generated identifiers
    func_name: str = ""
    weight_var_name: str = ""
    bias_var_name: str = ""
    bias_broadcast_var_name: str = ""
    
    # Convolution type flag
    is_grouped: bool = False      # True when groups > 1

    # Per-group dimensions (computed for group convolutions)
    group_c_in: int = 0           # C_in // groups
    group_c_out: int = 0          # C_out // groups

    @property
    def is_depthwise(self) -> bool:
        """Check if this is a depthwise convolution (groups == C_in == C_out)."""
        return self.groups == self.C_in == self.C_out and self.groups > 1

    def check_depthwise(self):
        """Check if this is a depthwise convolution. Deprecated: use classify_convolution()."""
        self.classify_convolution()
        return self.is_depthwise

    def classify_convolution(self):
        """
        Classify convolution and compute per-group dimensions.

        Convolution types (all handled uniformly):
        - Regular (groups=1): Single SAURIA call with full C_in, C_out
        - Grouped (groups>1): Loop over groups, each group_c_in->group_c_out
          (depthwise is just the special case where group_c_in=group_c_out=1)
        """
        # Validate divisibility
        if self.C_in % self.groups != 0:
            raise ValueError(
                f"Conv '{self.name}': C_in ({self.C_in}) must be "
                f"divisible by groups ({self.groups})"
            )
            exit()
        if self.C_out % self.groups != 0:
            raise ValueError(
                f"Conv '{self.name}': C_out ({self.C_out}) must be "
                f"divisible by groups ({self.groups})"
            )
            exit()

        # Compute per-group dimensions
        self.group_c_in = self.C_in // self.groups
        self.group_c_out = self.C_out // self.groups
        self.is_grouped = self.groups > 1


@dataclass
class TilingConfig:
    """Tiling configuration for a convolution."""
    C_out_tile: int
    Ch_tile: int  # Output height tile
    Cw_tile: int  # Output width tile
    C_in_tile: int
    X_used: int   # PEs used in X direction
    Y_used: int   # PEs used in Y direction
    
    def to_dict(self) -> dict:
        return {
            'C_tile_shape': [self.C_out_tile, self.Ch_tile, self.Cw_tile],
            'tile_cin': self.C_in_tile,
            'X_used': self.X_used,
            'Y_used': self.Y_used,
        }


# =============================================================================
# Auto-Tiling Engine
# =============================================================================

class TilingEngine:
    """
    Automated tiling selection for SAURIA accelerator.
    
    Constraints:
    1. X_used <= HW.X_dim
    2. Y_used <= HW.Y_dim  
    3. Input tile must fit in input buffer
    4. Weight tile must fit in weight buffer
    5. Output tile must fit in output buffer
    6. Tiles must evenly divide or be <= dimension size
    """
    
    def __init__(self, hw: HardwareParams):
        self.hw = hw
    
    def compute_buffer_requirements(
        self, 
        conv: ConvParams, 
        tiling: TilingConfig
    ) -> Tuple[int, int, int]:
        """
        Compute buffer sizes required for a given tiling.
        Returns (input_size, weight_size, output_size) in elements.
        """
        # Input tile size: need to account for kernel and dilation
        # Input H needed = (Ch_tile - 1) * stride + (Kh - 1) * dilation + 1
        h_in_tile = (tiling.Ch_tile - 1) * conv.stride_h + (conv.Kh - 1) * conv.dilation_h + 1
        w_in_tile = (tiling.Cw_tile - 1) * conv.stride_w + (conv.Kw - 1) * conv.dilation_w + 1
        
        input_size = tiling.C_in_tile * h_in_tile * w_in_tile
        weight_size = tiling.C_out_tile * tiling.C_in_tile * conv.Kh * conv.Kw
        output_size = tiling.C_out_tile * tiling.Ch_tile * tiling.Cw_tile
        
        return input_size, weight_size, output_size
    
    def is_valid_tiling(self, conv: ConvParams, tiling: TilingConfig) -> bool:
        """Check if a tiling configuration satisfies all hardware constraints."""

        # Trying modification to tiling: constraint C_out_tile = C_out
        if tiling.C_out_tile != conv.C_out:
            return False

        # Constraint 7-8: Tile sizes must be multiple of used PEs
        if tiling.C_out_tile % tiling.X_used != 0:
            return False
        if tiling.Cw_tile % tiling.Y_used != 0:
            return False

        # W_out must be a multiple of Cw_tile
        if conv.W_out % tiling.Cw_tile != 0:
            return False

        # C_out must be a multiple of C_out_tile
        if conv.C_out % tiling.C_out_tile != 0:
            return False


        # Constraint 1 & 2: PE array bounds
        if tiling.X_used > self.hw.X_dim:
            return False
        if tiling.Y_used > self.hw.Y_dim:
            return False

        # Constraint 6: Tile sizes must be positive and <= dimension
        if tiling.C_out_tile <= 0 or tiling.C_out_tile > conv.C_out:
            return False
        if tiling.C_in_tile <= 0 or tiling.C_in_tile > conv.C_in:
            return False
        if tiling.Ch_tile <= 0 or tiling.Ch_tile > conv.H_out:
            return False
        if tiling.Cw_tile <= 0 or tiling.Cw_tile > conv.W_out:
            return False
        
        # Constraint 3-5: Buffer sizes
        in_size, wt_size, out_size = self.compute_buffer_requirements(conv, tiling)
        
        if in_size > self.hw.input_buffer_size:
            return False
        if wt_size > self.hw.weight_buffer_size:
            return False
        if out_size > self.hw.output_buffer_size:
            return False

        return True
    
    def compute_pe_utilization(self, tiling: TilingConfig) -> float:
        """
        Compute PE utilization (throughput metric for SAURIA accelerator).
        Higher is better - this is the loss function to maximize.

        PE utilization = (X_used * Y_used) / (X_dim * Y_dim)

        Returns:
            PE utilization in range [0.0, 1.0]
        """
        return (tiling.X_used * tiling.Y_used) / (self.hw.X_dim * self.hw.Y_dim)
    
    def find_optimal_tiling(self, conv: ConvParams) -> TilingConfig:
        """
        Find optimal tiling configuration that maximizes PE utilization.

        Loss function: PE utilization = (X_used * Y_used) / (X_dim * Y_dim)

        Optimization strategy:
        1. Start with maximum PE dimensions (X_dim, Y_dim) to maximize utilization
        2. Search through valid tile configurations that satisfy all constraints
        3. Prioritize configurations with higher PE utilization

        All hardware constraints from is_valid_tiling() are preserved.
        """
        best_tiling = None
        best_pe_util = -1.0

        # Generate divisor candidates for dimensions
        def get_divisors(dim: int) -> List[int]:
            """Get all divisors of dim in descending order."""
            divisors = []
            for d in range(1, dim + 1):
                if dim % d == 0:
                    divisors.append(d)
            return sorted(divisors, reverse=True)

        # Strategy: Try PE configurations starting from largest (max utilization)
        # X_used and Y_used must be divisors of X_dim and Y_dim respectively
        x_pe_candidates = list(range(self.hw.X_dim, 0, -1))
        y_pe_candidates = list(range(self.hw.Y_dim, 0, -1))

        # For other dimensions, get divisors to ensure tiling constraints
        cout_candidates = get_divisors(conv.C_out)
        cin_candidates = get_divisors(conv.C_in)
        ch_candidates = get_divisors(conv.H_out)
        cw_candidates = get_divisors(conv.W_out)

        # Early exit tracking - stop if we found perfect utilization
        found_perfect = False

        # Optimize: iterate PE dimensions from largest to smallest (greedy for max utilization)
        for x_used in x_pe_candidates:
            if found_perfect:
                break

            for y_used in y_pe_candidates:
                if found_perfect:
                    break

                # Calculate PE utilization for this PE configuration
                current_pe_util = (x_used * y_used) / (self.hw.X_dim * self.hw.Y_dim)

                # Pruning: if this PE config can't beat best, skip it and all smaller configs
                if current_pe_util <= best_pe_util:
                    break  # All remaining y_used will have even lower utilization

                # Due to constraint: C_out_tile = C_out (line 237-238)
                cout_tile = conv.C_out

                # Constraint: C_out_tile % X_used == 0
                if cout_tile % x_used != 0:
                    continue

                # Try all valid combinations of remaining tile dimensions
                for cw_tile in cw_candidates:
                    # Constraint: Cw_tile % Y_used == 0
                    if cw_tile % y_used != 0:
                        continue

                    for cin_tile in cin_candidates:
                        for ch_tile in ch_candidates:
                            tiling = TilingConfig(
                                C_out_tile=cout_tile,
                                Ch_tile=ch_tile,
                                Cw_tile=cw_tile,
                                C_in_tile=cin_tile,
                                X_used=x_used,
                                Y_used=y_used,
                            )

                            # Validate all constraints
                            if not self.is_valid_tiling(conv, tiling):
                                continue

                            # Compute PE utilization (our loss function)
                            pe_util = self.compute_pe_utilization(tiling)

                            if pe_util > best_pe_util:
                                best_pe_util = pe_util
                                best_tiling = tiling

                                # Early exit if we achieve perfect utilization
                                if pe_util >= 0.9999:  # Account for floating point
                                    found_perfect = True
                                    break

                        if found_perfect:
                            break

                    if found_perfect:
                        break

        if best_tiling is None:
            raise ValueError(
                f"No valid tiling found for conv '{conv.name}' "
                f"(C_in={conv.C_in}, C_out={conv.C_out}, "
                f"H_out={conv.H_out}, W_out={conv.W_out}, "
                f"K={conv.Kh}x{conv.Kw})"
            )

        return best_tiling


# =============================================================================
# ONNX Parsing
# =============================================================================

class ONNXConvExtractor:
    """Extract convolution operations from ONNX model."""
    
    def __init__(self, model_path: str):
        self.model = onnx.load(model_path)
        
        # Run shape inference to populate intermediate tensor shapes
        try:
            self.model = shape_inference.infer_shapes(self.model)
        except Exception as e:
            print(f"Warning: Shape inference failed: {e}")
        
        self.graph = self.model.graph
        
        # Build tensor shape map
        self.tensor_shapes: Dict[str, List[int]] = {}
        self._build_shape_map()
        
        # Load initializers (weights)
        self.initializers: Dict[str, np.ndarray] = {}
        self._load_initializers()
    
    def _build_shape_map(self):
        """Build map of tensor name -> shape."""
        # From graph inputs
        for inp in self.graph.input:
            shape = []
            for dim in inp.type.tensor_type.shape.dim:
                shape.append(dim.dim_value if dim.dim_value > 0 else 1)
            self.tensor_shapes[inp.name] = shape
            print(inp.name, self.tensor_shapes[inp.name])
        
        for vi in self.graph.value_info:
            shape = []
            for dim in vi.type.tensor_type.shape.dim:
                shape.append(dim.dim_value if dim.dim_value > 0 else 1)
            self.tensor_shapes[vi.name] = shape
            print(vi.name, self.tensor_shapes[vi.name])
        
        for out in self.graph.output:
            shape = []
            for dim in out.type.tensor_type.shape.dim:
                shape.append(dim.dim_value if dim.dim_value > 0 else 1)
            self.tensor_shapes[out.name] = shape
            print(out.name, self.tensor_shapes[out.name])
        
        for init in self.graph.initializer:
            self.tensor_shapes[init.name] = list(init.dims)
            print(init.name, self.tensor_shapes[init.name])
    
    def _load_initializers(self):
        """Load weight tensors."""
        for init in self.graph.initializer:
            self.initializers[init.name] = numpy_helper.to_array(init)
    
    def _get_attribute(self, node, name, default=None):
        """Get attribute value from ONNX node."""
        for attr in node.attribute:
            if attr.name == name:
                if attr.type == onnx.AttributeProto.INTS:
                    return list(attr.ints)
                elif attr.type == onnx.AttributeProto.INT:
                    return attr.i
                elif attr.type == onnx.AttributeProto.FLOATS:
                    return list(attr.floats)
                elif attr.type == onnx.AttributeProto.FLOAT:
                    return attr.f
                elif attr.type == onnx.AttributeProto.STRING:
                    return attr.s.decode('utf-8')
        return default
    
    def _infer_output_shape(self, conv: ConvParams) -> Tuple[int, int]:
        """Infer output shape from conv parameters."""
        h_out = (
            (conv.H_in + conv.pad_top + conv.pad_bottom - 
             conv.dilation_h * (conv.Kh - 1) - 1) // conv.stride_h + 1
        )
        w_out = (
            (conv.W_in + conv.pad_left + conv.pad_right - 
             conv.dilation_w * (conv.Kw - 1) - 1) // conv.stride_w + 1
        )
        return h_out, w_out
    
    def _sanitize_name(self, name: str) -> str:
        """Convert ONNX name to valid C identifier."""
        # Replace invalid characters with underscore
        sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', name)
        # Ensure doesn't start with number
        if sanitized and sanitized[0].isdigit():
            sanitized = '_' + sanitized
        return sanitized
    
    def extract_convolutions(self) -> List[ConvParams]:
        """Extract all Conv nodes from the model."""
        convs = []
        conv_count = 0
        
        for node in self.graph.node:
            if node.op_type != 'Conv':
                continue
            
            conv_count += 1
            raw_name = node.name if node.name else f"conv_{conv_count}"
            sanitized_name = self._sanitize_name(raw_name)
            
            # Get input/weight/bias tensor names
            input_tensor = node.input[0]
            weight_tensor = node.input[1]
            bias_tensor = node.input[2] if len(node.input) > 2 else None
            output_tensor = node.output[0]
            
            # Get shapes
            if input_tensor not in self.tensor_shapes:
                raise ValueError(f"Unknown input tensor shape: {input_tensor}")
                exit()
            if weight_tensor not in self.tensor_shapes:
                raise ValueError(f"Unknown weight tensor shape: {weight_tensor}")
                exit()
            
            input_shape = self.tensor_shapes[input_tensor]
            weight_shape = self.tensor_shapes[weight_tensor]
            
            # Extract attributes
            strides = self._get_attribute(node, 'strides', [1, 1])
            dilations = self._get_attribute(node, 'dilations', [1, 1])
            pads = self._get_attribute(node, 'pads', [0, 0, 0, 0])
            groups = self._get_attribute(node, 'group', 1)

            # Check for padding and warn if present
            if any(p != 0 for p in pads):
                print(f"WARNING: Conv '{raw_name}' has padding {pads} which is not supported and will be ignored")

            
            conv = ConvParams(
                name=sanitized_name,
                node_name=raw_name,
                C_in=input_shape[1],
                H_in=input_shape[2],
                W_in=input_shape[3],
                C_out=weight_shape[0],
                Kh=weight_shape[2],
                Kw=weight_shape[3],
                H_out=0,
                W_out=0,
                stride_h=strides[0],
                stride_w=strides[1] if len(strides) > 1 else strides[0],
                dilation_h=dilations[0],
                dilation_w=dilations[1] if len(dilations) > 1 else dilations[0],
                pad_top=pads[0],
                pad_left=pads[1],
                pad_bottom=pads[2] if len(pads) > 2 else pads[0],
                pad_right=pads[3] if len(pads) > 3 else pads[1],
                groups=groups,
                input_tensor=f"{input_tensor}",
                weight_tensor=weight_tensor,
                bias_tensor=bias_tensor,
                output_tensor=f"{output_tensor}",
                func_name=f"sauria_{sanitized_name}",
                weight_var_name=f"tensor_{sanitized_name}_weight",
                bias_var_name=f"tensor_{sanitized_name}_bias" if bias_tensor else "",
                bias_broadcast_var_name=f"tensor_{sanitized_name}_bias_broadcast" if bias_tensor else "",
            )
            
            # Compute output shape
            if output_tensor in self.tensor_shapes:
                out_shape = self.tensor_shapes[output_tensor]
                conv.H_out = out_shape[2]
                conv.W_out = out_shape[3]
            else:
                conv.H_out, conv.W_out = self._infer_output_shape(conv)
            
            # Check if depthwise
            conv.check_depthwise()
            
            convs.append(conv)
        
        return convs
    
    def get_weights(self, tensor_name: str) -> Optional[np.ndarray]:
        """Get weight tensor if available."""
        return self.initializers.get(tensor_name)


# =============================================================================
# Weight Reordering for SAURIA
# =============================================================================

def reorder_weights_for_sauria(weights: np.ndarray, conv: ConvParams) -> np.ndarray:
    """
    Reorder weight tensor from ONNX format to SAURIA memory layout.

    ONNX weight format: [C_out, C_in/groups, Kh, Kw]

    SAURIA memory layouts:
    - Standard (groups=1): [C_in, Kh, Kw, C_out] - K (output channels) contiguous
    - Grouped (groups>1): [groups, group_c_in, Kh, Kw, group_c_out] -
      each group's weights contiguous for sequential processing

    Args:
        weights: Weight tensor in ONNX format [C_out, C_in/groups, Kh, Kw]
        conv: ConvParams with classification already done (call classify_convolution first)

    Returns:
        Reordered weight tensor for SAURIA
    """
    if weights.ndim != 4:
        raise ValueError(f"Expected 4D weight tensor, got {weights.ndim}D")
        exit()

    C_out, C_in_per_group, Kh, Kw = weights.shape

    if not conv.is_grouped:
        # Standard convolution (groups=1): ONNX [K, C, H, W] -> SAURIA [C, H, W, K]
        reordered = np.transpose(weights, (1, 2, 3, 0))
        return reordered
    else:
        # Grouped convolution (includes depthwise)
        # Reshape to expose group structure:
        # [C_out, C_in/groups, Kh, Kw] -> [groups, group_c_out, group_c_in, Kh, Kw]
        weights_grouped = weights.reshape(
            conv.groups, conv.group_c_out, conv.group_c_in, Kh, Kw
        )

        # Reorder within each group to SAURIA format:
        # [groups, group_c_out, group_c_in, Kh, Kw] -> [groups, group_c_in, Kh, Kw, group_c_out]
        reordered = np.transpose(weights_grouped, (0, 2, 3, 4, 1))

        return reordered


def reorder_bias_for_sauria(bias: np.ndarray) -> np.ndarray:
    """
    Reorder bias tensor for SAURIA.
    Bias is 1D [C_out], no reordering needed.
    """
    return bias


def create_group_conv_params(conv: ConvParams) -> ConvParams:
    """
    Create a ConvParams representing a single group's convolution.

    Used for tiling computation and SAURIA configuration when processing
    grouped convolutions. The returned ConvParams has per-group dimensions
    and groups=1, allowing the standard tiling and configuration logic to work.

    Args:
        conv: Original ConvParams with groups > 1 (must have classify_convolution() called)

    Returns:
        ConvParams for a single group's convolution
    """
    group_conv = ConvParams(
        name=conv.name + "_group",
        node_name=conv.node_name,
        # Per-group input dimensions
        C_in=conv.group_c_in,
        H_in=conv.H_in,
        W_in=conv.W_in,
        # Per-group output dimensions
        C_out=conv.group_c_out,
        Kh=conv.Kh,
        Kw=conv.Kw,
        H_out=conv.H_out,
        W_out=conv.W_out,
        # Convolution parameters (same for all groups)
        stride_h=conv.stride_h,
        stride_w=conv.stride_w,
        dilation_h=conv.dilation_h,
        dilation_w=conv.dilation_w,
        pad_top=conv.pad_top,
        pad_bottom=conv.pad_bottom,
        pad_left=conv.pad_left,
        pad_right=conv.pad_right,
        groups=1,  # Single group for tiling purposes
        # Copy tensor names for reference
        input_tensor=conv.input_tensor,
        weight_tensor=conv.weight_tensor,
        bias_tensor=conv.bias_tensor,
        output_tensor=conv.output_tensor,
    )
    # Set per-group dimensions directly (no need to call classify_convolution)
    group_conv.group_c_in = conv.group_c_in
    group_conv.group_c_out = conv.group_c_out
    group_conv.is_grouped = False

    return group_conv


# =============================================================================
# Code Generation
# =============================================================================

class CodeGenerator:
    """Generates C code for SAURIA integration."""
    
    def __init__(
        self,
        model_name: str,
        hw: HardwareParams,
        output_dir: Path,
        sauria_modules_path: Optional[str] = None,
    ):
        self.model_name = model_name
        self.hw = hw
        self.output_dir = output_dir
        self.sauria_modules_path = sauria_modules_path
        
        # Track weight data for generation
        self.weight_entries: List[Dict[str, Any]] = []
        self.total_weight_offset = 0
    
    def _get_c_type(self) -> str:
        """Get C type for weights based on hardware config."""
        # if self.hw.IB_W == 16:
        #     return "uint16_t"  # FP16 stored as uint16
        if self.hw.IB_W == 16:
            return "_Float16"  # FP16 stored as _Float16
        elif self.hw.IB_W == 8:
            return "int8_t"
        else:
            return "uint32_t"
    
    def _get_output_c_type(self) -> str:
        """Get C type for output based on hardware config."""
        if self.hw.OC_W == 16:
            return "uint16_t"
        elif self.hw.OC_W == 32:
            return "int32_t"
        else:
            return "uint32_t"
    
    def _format_array_data(self, data: np.ndarray, elements_per_line: int = 8) -> str:
        """Format numpy array as C array initializer."""
        flat = data.flatten()
        
        # # Convert to appropriate format
        # if self.hw.IB_W == 16 and self.hw.IA_W == 16:  # FP16
        #     # Store FP16 as uint16 hex values
        #     fp16_data = data.astype(np.float16)
        #     flat = fp16_data.view(np.uint16).flatten()
        #     lines = []
        #     for i in range(0, len(flat), elements_per_line):
        #         chunk = flat[i:i+elements_per_line]
        #         line = ", ".join(f"0x{v:04x}" for v in chunk)
        #         lines.append(f"    {line},")
        #     return "\n".join(lines)
        if self.hw.IB_W == 16 and self.hw.IA_W == 16:  # FP16
            # Store FP16 as _Float16
            fp16_data = data.astype(np.float16)
            flat = data.flatten()
            lines = []
            for i in range(0, len(flat), elements_per_line):
                chunk = flat[i:i+elements_per_line]
                line = ", ".join(f"{v}" for v in chunk)
                lines.append(f"    {line},")
            return "\n".join(lines)
        else:
            # Integer types
            lines = []
            for i in range(0, len(flat), elements_per_line):
                chunk = flat[i:i+elements_per_line]
                line = ", ".join(str(int(v)) for v in chunk)
                lines.append(f"    {line},")
            return "\n".join(lines)
    
    def add_weights(
        self,
        conv: ConvParams,
        weights: np.ndarray,
        bias: Optional[np.ndarray] = None,
    ):
        """Register weights for a convolution."""
        weight_size = weights.size
        bias_size = bias.size if bias is not None else 0

        entry = {
            'conv_name': conv.name,
            'weight_var': conv.weight_var_name,
            'weight_data': weights,
            'weight_size': weight_size,
            'weight_offset': self.total_weight_offset,
            'weight_shape': list(weights.shape),
            'bias_var': conv.bias_var_name if bias is not None else None,
            'bias_data': bias,
            'bias_size': bias_size,
            'bias_offset': self.total_weight_offset + weight_size if bias is not None else 0,
            'groups': conv.groups,
            # For bias broadcast buffer (preload approach)
            'bias_broadcast_var': conv.bias_broadcast_var_name if bias is not None else None,
            'C_out': conv.C_out,
            'H_out': conv.H_out,
            'W_out': conv.W_out,
        }

        self.weight_entries.append(entry)
        self.total_weight_offset += weight_size + bias_size
    
    def generate_weights_header(self) -> str:
        """Generate model_weights.h with all weight data (single file)."""
        guard = f"{self.model_name.upper()}_WEIGHTS_H"
        c_type = self._get_c_type()
        
        lines = [
            "/* AUTO-GENERATED FILE - DO NOT EDIT */",
            f"/* Model: {self.model_name} */",
            f"/* Hardware: {self.hw.name} */",
            f"/* Total weights: {self.total_weight_offset} elements ({self.total_weight_offset * self.hw.IB_W // 8} bytes) */",
            "/*",
            " * Weight layout: SAURIA format",
            " * - Standard conv: [C, H, W, K] - K (C_out) is contiguous",
            " * - Depthwise conv: [Kh, Kw, C] - C is contiguous",
            " * - Converted from ONNX format [K, C, H, W]",
            " */",
            "",
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            "#include <stdint.h>",
            "#include <stddef.h>",
            "",
            "/* ============================================ */",
            "/* Weight Tensor Data                           */",
            "/* ============================================ */",
            "",
        ]
        
        # Weight data definitions
        for entry in self.weight_entries:
            shape_comment = "x".join(str(d) for d in entry['weight_shape'])
            groups = entry.get('groups', 1)
            if groups > 1:
                conv_type = f"groups={groups}"
            else:
                conv_type = "standard"
            lines.append(f"/* {entry['conv_name']} weights ({conv_type}): [{shape_comment}] = {entry['weight_size']} elements */")
            lines.append(f"__attribute__((section(\".weights\"), aligned(16)))")
            lines.append(f"static const {c_type} {entry['weight_var']}[{entry['weight_size']}] = {{")
            lines.append(self._format_array_data(entry['weight_data']))
            lines.append("};")
            lines.append("")

            if entry['bias_var'] and entry['bias_data'] is not None:
                lines.append(f"/* {entry['conv_name']} bias: {entry['bias_size']} elements */")
                lines.append(f"__attribute__((section(\".weights\"), aligned(16)))")
                lines.append(f"static const {c_type} {entry['bias_var']}[{entry['bias_size']}] = {{")
                lines.append(self._format_array_data(entry['bias_data']))
                lines.append("};")
                lines.append("")

                # Generate bias broadcast buffer: bias[k] replicated across [K, H, W]
                # This is what SAURIA DMA reads as the preload (C_tensor) when preload_en=1
                C_out = entry['C_out']
                H_out = entry['H_out']
                W_out = entry['W_out']
                broadcast_size = C_out * H_out * W_out
                bias_data = entry['bias_data']
                # Broadcast: for each k, replicate bias[k] across H*W spatial positions
                bias_broadcast = np.repeat(bias_data, H_out * W_out)
                broadcast_var = entry['bias_broadcast_var']
                lines.append(f"/* {entry['conv_name']} bias broadcast: [{C_out}x{H_out}x{W_out}] = {broadcast_size} elements */")
                lines.append(f"/* Layout: [K, H, W] with bias[k] replicated across spatial dims */")
                lines.append(f"__attribute__((section(\".weights\"), aligned(16)))")
                lines.append(f"static const {c_type} {broadcast_var}[{broadcast_size}] = {{")
                lines.append(self._format_array_data(bias_broadcast))
                lines.append("};")
                lines.append("")

        # Weight lookup table
        lines.extend([
            "/* ============================================ */",
            "/* Weight Lookup Table                          */",
            "/* ============================================ */",
            "",
            "typedef struct {",
            "    const char* name;",
            f"    const {c_type}* weights;",
            f"    const {c_type}* bias;",
            f"    const {c_type}* bias_broadcast;",
            "    uint32_t weight_size;",
            "    uint32_t bias_size;",
            "    uint32_t bias_broadcast_size;",
            "    uint16_t groups;",
            "} weight_entry_t;",
            "",
            f"#define NUM_WEIGHT_ENTRIES {len(self.weight_entries)}",
            "",
            "static const weight_entry_t weight_table[NUM_WEIGHT_ENTRIES] = {",
        ])
        
        for entry in self.weight_entries:
            bias_ptr = entry['bias_var'] if entry['bias_var'] else "NULL"
            bias_bcast_ptr = entry['bias_broadcast_var'] if entry.get('bias_broadcast_var') else "NULL"
            bias_size = entry['bias_size'] if entry['bias_var'] else 0
            bias_bcast_size = entry['C_out'] * entry['H_out'] * entry['W_out'] if entry.get('bias_broadcast_var') else 0
            groups = entry.get('groups', 1)
            lines.append(f"    {{ \"{entry['conv_name']}\", {entry['weight_var']}, {bias_ptr}, {bias_bcast_ptr}, {entry['weight_size']}, {bias_size}, {bias_bcast_size}, {groups} }},")
        
        lines.extend([
            "};",
            "",
            f"#endif /* {guard} */",
        ])
        
        return "\n".join(lines)
    
    def generate_conv_function(
        self,
        conv: ConvParams,
        tiling: TilingConfig,
        controller_args: Optional[List[int]] = None,
    ) -> str:
        """
        Generate a single convolution function.

        Dispatches based on groups:
        - groups=1: Single SAURIA call
        - groups>1: Loop over groups (includes depthwise as special case)
        """
        if not conv.is_grouped:
            # Regular convolution: single SAURIA call
            if controller_args is None:
                return self._generate_conv_function_stub(conv, tiling)
            else:
                return self._generate_conv_function_real(conv, tiling, controller_args)
        else:
            # Grouped convolution (includes depthwise): loop over groups
            return self._generate_grouped_conv_function(conv, tiling, controller_args)
    
    def _generate_conv_function_stub(self, conv: ConvParams, tiling: TilingConfig) -> str:
        """Generate stub function (for testing without SAURIA modules)."""
        lines = [
            f"/*",
            f" * {conv.func_name}",
            f" * Input:  [{conv.C_in}, {conv.H_in}, {conv.W_in}]",
            f" * Weight: [{conv.C_out}, {conv.C_in // conv.groups}, {conv.Kh}, {conv.Kw}]",
            f" * Output: [{conv.C_out}, {conv.H_out}, {conv.W_out}]",
            f" * Stride: [{conv.stride_h}, {conv.stride_w}], Dilation: [{conv.dilation_h}, {conv.dilation_w}]",
            f" * Tiling: C_out={tiling.C_out_tile}, Ch={tiling.Ch_tile}, Cw={tiling.Cw_tile}, C_in={tiling.C_in_tile}",
            f" * PE: X={tiling.X_used}, Y={tiling.Y_used}",
            f" */",
            f"static inline int {conv.func_name}(",
            f"    uint32_t input_addr,",
            f"    uint32_t weight_addr,",
            f"    uint32_t output_addr",
            f") {{",
            f"    /* TODO: Replace with actual SAURIA config from conv_gen() */",
            f"    /* Placeholder - integrate with SAURIA modules */",
            f"    (void)input_addr;",
            f"    (void)weight_addr;",
            f"    (void)output_addr;",
            f"    return 0;",
            f"}}",
        ]
        return "\n".join(lines)
    
    def _generate_conv_function_real(
        self,
        conv: ConvParams,
        tiling: TilingConfig,
        controller_args: List[int],
    ) -> str:
        """Generate real function with SAURIA register configuration."""
        lines = [
            f"/*",
            f" * {conv.func_name}",
            f" * Input:  [{conv.C_in}, {conv.H_in}, {conv.W_in}]",
            f" * Weight: [{conv.C_out}, {conv.C_in // conv.groups}, {conv.Kh}, {conv.Kw}]",
            f" * Output: [{conv.C_out}, {conv.H_out}, {conv.W_out}]",
            f" * Stride: [{conv.stride_h}, {conv.stride_w}], Dilation: [{conv.dilation_h}, {conv.dilation_w}]",
            f" * Padding: top={conv.pad_top}, bottom={conv.pad_bottom}, left={conv.pad_left}, right={conv.pad_right}",
            f" * Tiling: C_out={tiling.C_out_tile}, Ch={tiling.Ch_tile}, Cw={tiling.Cw_tile}, C_in={tiling.C_in_tile}",
            f" * PE: X={tiling.X_used}, Y={tiling.Y_used}",
            f" */",
            f"static inline int {conv.func_name}(",
            f"    uint32_t input_addr,",
            f"    uint32_t weight_addr,",
            f"    uint32_t output_addr",
            f") {{",
            f"    /* Configure SAURIA controller */",
        ]
        
        for i, val in enumerate(controller_args):
            if i == 18:
                lines.append(f"    /* Input tensor address */")
                lines.append(f"    write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, input_addr);")
            elif i == 19:
                lines.append(f"    /* Weight tensor address */")
                lines.append(f"    write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, weight_addr);")
            elif i == 20:
                lines.append(f"    /* Output tensor address */")
                lines.append(f"    write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, output_addr);")
            elif i == 22:
                lines.append(f"    /* SAURIA core registers */")
                lines.append(f"    write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, 0x{val:x});")
            else:
                lines.append(f"    write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, 0x{val:x});")
        
        lines.extend([
            f"",
            f"    /* Start computation */",
            f"#ifdef SAURIA_PROFILING",
            f"    uint64_t _t0 = get_cycles();",
            f"#endif",
            f"    write_reg32(CONTROLLER_BASEADDR + 0x0, 0x3);",
            f"",
            f"    /* Wait for completion */",
            f"    uint32_t ctrl_status;",
            f"    for (uint32_t i = 0; i <= TIMEOUT; i++) {{",
            f"        ctrl_status = read_reg32(CONTROLLER_BASEADDR + 0x0);",
            f"        if (ctrl_status & 0x2) {{",
            f"#ifdef SAURIA_PROFILING",
            f"            prof_record(\" (sauria) {conv.func_name}\", get_cycles() - _t0);",
            f"#endif",
            f"            return 0; /* Success */",
            f"        }}",
            f"        for (volatile int d = 0; d < 100; d++);",
            f"    }}",
            f"    return -1; /* Timeout */",
            f"}}",
        ])
        
        return "\n".join(lines)

    def _generate_grouped_conv_function(
        self,
        conv: ConvParams,
        tiling: TilingConfig,
        controller_args: Optional[List[int]],
    ) -> str:
        """
        Generate grouped convolution function.
        Implements as multiple per-group convolutions in a loop.

        Each group processes:
        - Input: group_c_in channels
        - Output: group_c_out channels
        - Weights: [group_c_out, group_c_in, Kh, Kw] per group
        """
        num_groups = conv.groups
        group_c_in = conv.group_c_in
        group_c_out = conv.group_c_out

        # Calculate stride sizes for addressing
        # Input: [C_in, H_in, W_in] -> each group has group_c_in channels
        input_group_stride = group_c_in * conv.H_in * conv.W_in

        # Output: [C_out, H_out, W_out] -> each group has group_c_out channels
        output_group_stride = group_c_out * conv.H_out * conv.W_out

        # Weights: [groups, group_c_in, Kh, Kw, group_c_out] in SAURIA format
        weight_group_stride = group_c_in * conv.Kh * conv.Kw * group_c_out

        lines = [
            f"/*",
            f" * {conv.func_name}",
            f" * GROUPED CONVOLUTION - {num_groups} groups, each with:",
            f" *   Input:  [{group_c_in}, {conv.H_in}, {conv.W_in}]",
            f" *   Weight: [{group_c_out}, {group_c_in}, {conv.Kh}, {conv.Kw}]",
            f" *   Output: [{group_c_out}, {conv.H_out}, {conv.W_out}]",
            f" * Total Input:  [{conv.C_in}, {conv.H_in}, {conv.W_in}]",
            f" * Total Output: [{conv.C_out}, {conv.H_out}, {conv.W_out}]",
            f" * Stride: [{conv.stride_h}, {conv.stride_w}], Dilation: [{conv.dilation_h}, {conv.dilation_w}]",
            f" * Padding: top={conv.pad_top}, bottom={conv.pad_bottom}, left={conv.pad_left}, right={conv.pad_right}",
            f" *",
            f" * Per-group tiling: C_out={tiling.C_out_tile}, Ch={tiling.Ch_tile}, "
            f"Cw={tiling.Cw_tile}, C_in={tiling.C_in_tile}",
            f" * PE: X={tiling.X_used}, Y={tiling.Y_used}",
            f" */",
            f"static inline int {conv.func_name}(",
            f"    uint32_t input_addr,",
            f"    uint32_t weight_addr,",
            f"    uint32_t output_addr",
            f") {{",
            f"    uint32_t grp_input_addr;",
            f"    uint32_t grp_weight_addr;",
            f"    uint32_t grp_output_addr;",
            f"    uint32_t ctrl_status;",
            f"",
            f"    /* Process each group */",
            f"#ifdef SAURIA_PROFILING",
            f"    uint64_t _t0 = get_cycles();",
            f"#endif",
            f"    for (int grp = 0; grp < {num_groups}; grp++) {{",
            f"        /* Calculate per-group addresses */",
            f"        grp_input_addr = input_addr + grp * {input_group_stride} * sizeof(uint16_t);",
            f"        grp_weight_addr = weight_addr + grp * {weight_group_stride} * sizeof(uint16_t);",
            f"        grp_output_addr = output_addr + grp * {output_group_stride} * sizeof(uint16_t);",
            f"",
        ]

        if controller_args is not None:
            # Generate actual register writes
            lines.append(f"        /* Configure SAURIA for group convolution */")
            for i, val in enumerate(controller_args):
                if i == 18:
                    lines.append(f"        write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, grp_input_addr);")
                elif i == 19:
                    lines.append(f"        write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, grp_weight_addr);")
                elif i == 20:
                    lines.append(f"        write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, grp_output_addr);")
                else:
                    lines.append(f"        write_reg32(CONTROLLER_BASEADDR + 0x10 + 0x{i << 2:x}, 0x{val:x});")
        else:
            # Stub version
            lines.extend([
                f"        /* TODO: Configure SAURIA registers for group convolution */",
                f"        (void)grp_input_addr;",
                f"        (void)grp_weight_addr;",
                f"        (void)grp_output_addr;",
            ])

        lines.extend([
            f"",
            f"        /* Start computation for this group */",
            f"        write_reg32(CONTROLLER_BASEADDR + 0x0, 0x3);",
            f"",
            f"        /* Wait for completion */",
            f"        for (uint32_t i = 0; i <= TIMEOUT; i++) {{",
            f"            ctrl_status = read_reg32(CONTROLLER_BASEADDR + 0x0);",
            f"            if (ctrl_status & 0x2) {{",
            f"                break;",
            f"            }}",
            f"            for (volatile int d = 0; d < 100; d++);",
            f"        }}",
            f"",
            f"        if (!(ctrl_status & 0x2)) {{",
            f"            return -(grp + 1); /* Return negative group number on timeout */",
            f"        }}",
            f"    }}",
            f"",
            f"#ifdef SAURIA_PROFILING",
            f"    prof_record(\" (sauria) {conv.func_name}\", get_cycles() - _t0);",
            f"#endif",
            f"    return 0; /* Success */",
            f"}}",
        ])

        return "\n".join(lines)

    def generate_convs_header(
        self,
        conv_functions: List[str],
        convs: List[ConvParams],
    ) -> str:
        """Generate model_convs.h with all convolution functions."""
        guard = f"{self.model_name.upper()}_CONVS_H"

        # Count convolution types
        num_grouped = sum(1 for c in convs if c.is_grouped)
        num_standard = len(convs) - num_grouped

        lines = [
            "/* AUTO-GENERATED - DO NOT EDIT */",
            f"/* Model: {self.model_name} */",
            f"/* Hardware: {self.hw.name} */",
            f"/* Standard convolutions: {num_standard} */",
            f"/* Grouped convolutions: {num_grouped} (implemented as multi-group loops) */",
            "",
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            "#include <stdint.h>",
            "#include <stdio.h>",
            "",
            "#include \"sauria_address_map.h\"",
            "#include \"xil_io.h\"",
            "",
            "#ifdef SAURIA_PROFILING",
            "#include \"timer_utils.h\"",
            "#include \"profiling_utils.h\"",
            "#endif",
            "",
            "#define write_reg32 Xil_Out32",
            "#define read_reg32 Xil_In32",
            "",
            "#define TIMEOUT 9999999999999",
            "",
            "/* ============================================ */",
            f"/* SAURIA Convolution Functions ({len(convs)} total)  */",
            "/* ============================================ */",
            "",
        ]
        
        # Add all function implementations
        for func_code in conv_functions:
            lines.append(func_code)
            lines.append("")
        
        # Add convenience dispatch table
        lines.extend([
            "/* ============================================ */",
            "/* Convolution dispatch table                   */",
            "/* ============================================ */",
            "",
            "typedef int (*conv_func_t)(uint32_t, uint32_t, uint32_t);",
            "",
            "typedef struct {",
            "    const char* name;",
            "    conv_func_t func;",
            "    uint16_t groups;",
            "} conv_entry_t;",
            "",
            f"#define NUM_CONV_ENTRIES {len(convs)}",
            "",
            "static const conv_entry_t conv_table[NUM_CONV_ENTRIES] = {",
        ])

        for conv in convs:
            lines.append(f"    {{ \"{conv.name}\", {conv.func_name}, {conv.groups} }},")
        
        lines.extend([
            "};",
            "",
            f"#endif /* {guard} */",
        ])
        
        return "\n".join(lines)


# =============================================================================
# SAURIA Module Integration
# =============================================================================

def get_sauria_controller_args_group(
    conv: ConvParams,
    tiling: TilingConfig,
    hw_params_name: str,
    sauria_path: str,
) -> Optional[List[int]]:
    """
    Generate SAURIA controller arguments for a single group's convolution.

    This unified function works for all convolution types:
    - Standard (groups=1): Uses full C_in, C_out
    - Depthwise (groups=C_in=C_out): Uses C_in=1, C_out=1
    - Grouped (1 < groups < C_in): Uses group_c_in, group_c_out

    The function uses the pre-computed group_c_in and group_c_out values
    from conv (set by classify_convolution()) to configure SAURIA for
    processing a single group.

    Args:
        conv: ConvParams with classify_convolution() already called
        tiling: TilingConfig computed for a single group's dimensions
        hw_params_name: Hardware configuration name
        sauria_path: Path to SAURIA modules

    Returns:
        List of controller register values, or None if error
    """
    HW_PARAMS = hwv.get_params(hw_params_name)

    # Use per-group dimensions (for non-grouped convs, these equal full dims)
    tensor_A_shape = (conv.group_c_in, conv.H_in, conv.W_in)
    tensor_B_shape = (conv.group_c_out, conv.group_c_in, conv.Kh, conv.Kw)
    tensor_C_shape = (conv.group_c_out, conv.H_out, conv.W_out)
    tensor_shapes = [tensor_A_shape, tensor_B_shape, tensor_C_shape]

    TILING_DICT = tiling.to_dict()
    has_bias = conv.bias_tensor is not None
    needs_accumulation = (tiling.C_in_tile < conv.group_c_in)

    CONV_DICT = slib.get_conv_dict(
        tensor_shapes,
        TILING_DICT,
        HW_PARAMS,
        d=conv.dilation_h,
        s=conv.stride_h,
        preloads=has_bias or needs_accumulation
    )

    sauria_regs, N_REGS = cfg.get_sauria_regs(CONV_DICT, HW_PARAMS, silent=True)
    _, _, _, loop_order = ex.get_tiling_loops(CONV_DICT)

    offsets = [0, 0, 0]  # Actual offsets computed at runtime in generated C code
    controller_args = cfg.get_controller_regs(
        CONV_DICT, sauria_regs, N_REGS, offsets, loop_order
    )
    return controller_args


# Legacy aliases for backward compatibility
def get_sauria_controller_args(
    conv: ConvParams,
    tiling: TilingConfig,
    hw_params_name: str,
    sauria_path: str,
) -> Optional[List[int]]:
    """Legacy wrapper - use get_sauria_controller_args_group instead."""
    return get_sauria_controller_args_group(conv, tiling, hw_params_name, sauria_path)


def get_sauria_controller_args_depthwise(
    conv: ConvParams,
    tiling: TilingConfig,
    hw_params_name: str,
    sauria_path: str,
) -> Optional[List[int]]:
    """Legacy wrapper - use get_sauria_controller_args_group instead."""
    return get_sauria_controller_args_group(conv, tiling, hw_params_name, sauria_path)


# =============================================================================
# Main Pipeline
# =============================================================================

def process_onnx_model(
    model_path: str,
    hw_config: str,
    output_dir: str,
    sauria_path: Optional[str] = None,
) -> Dict:
    """
    Main entry point: process ONNX model and generate all headers.

    Handles all convolution types uniformly:
    - groups=1: Single SAURIA call
    - groups>1: Loop over groups (each group processes group_c_in -> group_c_out channels)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_name = Path(model_path).stem
    model_name = re.sub(r'[^a-zA-Z0-9_]', '_', model_name)

    if hw_config not in HW_CONFIGS:
        raise ValueError(f"Unknown hardware config: {hw_config}")
        exit()
    hw = HardwareParams.get_params(hw_config)

    # Extract convolutions
    print(f"Loading ONNX model: {model_path}")
    extractor = ONNXConvExtractor(model_path)
    convs = extractor.extract_convolutions()
    print(f"Found {len(convs)} Conv operations")

    # Initialize
    tiling_engine = TilingEngine(hw)
    code_gen = CodeGenerator(model_name, hw, output_path, sauria_path)

    conv_functions = []
    manifest = {
        'model': model_path,
        'model_name': model_name,
        'hardware': hw_config,
        'convolutions': {},
    }

    # Process each convolution
    for conv in convs:
        print(f"\nProcessing: {conv.name}")

        # Classify convolution and compute per-group dimensions
        conv.classify_convolution()

        # Log convolution info
        if conv.is_grouped:
            print(f"  Grouped convolution: {conv.groups} groups, each "
                  f"{conv.group_c_in} -> {conv.group_c_out} channels")
        print(f"  Input:  C={conv.C_in}, H={conv.H_in}, W={conv.W_in}")
        print(f"  Kernel: {conv.Kh}x{conv.Kw}, stride={conv.stride_h}, dilation={conv.dilation_h}")
        print(f"  Output: C={conv.C_out}, H={conv.H_out}, W={conv.W_out}")
        
        has_bias = conv.bias_tensor is not None
        print(f"  has_bias={has_bias}")
        # Compute tiling for per-group dimensions
        if conv.is_grouped:
            # For grouped/depthwise convolutions, use per-group dimensions for tiling
            group_conv = create_group_conv_params(conv)
            try:
                tiling = tiling_engine.find_optimal_tiling(group_conv)
                print(f"  Per-group tiling: C_out={tiling.C_out_tile}, Ch={tiling.Ch_tile}, "
                      f"Cw={tiling.Cw_tile}, C_in={tiling.C_in_tile}")
                print(f"  PE: X={tiling.X_used}, Y={tiling.Y_used}")
            except ValueError as e:
                print(f"  ERROR: {e}")
                exit()
                continue
        else:
            # Standard convolution: use full dimensions
            try:
                tiling = tiling_engine.find_optimal_tiling(conv)
                print(f"  Tiling: C_out={tiling.C_out_tile}, Ch={tiling.Ch_tile}, "
                      f"Cw={tiling.Cw_tile}, C_in={tiling.C_in_tile}")
                print(f"  PE: X={tiling.X_used}, Y={tiling.Y_used}")
            except ValueError as e:
                print(f"  ERROR: {e}")
                exit()
                continue

        # Get weights and reorder for SAURIA
        weights = extractor.get_weights(conv.weight_tensor)
        bias = extractor.get_weights(conv.bias_tensor) if conv.bias_tensor else None

        if weights is not None:
            weights_reordered = reorder_weights_for_sauria(weights, conv)
            bias_reordered = reorder_bias_for_sauria(bias) if bias is not None else None
            code_gen.add_weights(conv, weights_reordered, bias_reordered)
            print(f"  Weight shape (SAURIA): {weights_reordered.shape}")

        # Generate controller args using unified function
        controller_args = None
        if sauria_path:
            try:
                controller_args = get_sauria_controller_args_group(
                    conv, tiling, hw_config, sauria_path
                )
                print(f"  Generated SAURIA config: {len(controller_args)} registers")
            except Exception as e:
                print(f"  Warning: Could not generate SAURIA config: {e}")

        # Generate function code
        func_code = code_gen.generate_conv_function(conv, tiling, controller_args)
        conv_functions.append(func_code)

        # Add to manifest
        manifest['convolutions'][conv.name] = {
            'function_name': conv.func_name,
            'weight_var': conv.weight_var_name,
            'bias_var': conv.bias_var_name if conv.bias_tensor else None,
            'bias_broadcast_var': conv.bias_broadcast_var_name if conv.bias_tensor else None,
            'input_tensor': conv.input_tensor,
            'output_tensor': conv.output_tensor,
            'C_out': conv.C_out,
            'H_out': conv.H_out,
            'W_out': conv.W_out,
            'tiling': tiling.to_dict(),
            'groups': conv.groups,
            'group_c_in': conv.group_c_in,
            'group_c_out': conv.group_c_out,
        }

    # Generate output files
    print(f"\nGenerating output files...")

    # Weights header
    weights_h_path = output_path / f"{model_name}_weights.h"
    with open(weights_h_path, 'w') as f:
        f.write(code_gen.generate_weights_header())
    print(f"  {weights_h_path}")

    # Convolutions header
    convs_h_path = output_path / f"{model_name}_convs.h"
    with open(convs_h_path, 'w') as f:
        f.write(code_gen.generate_convs_header(conv_functions, convs))
    print(f"  {convs_h_path}")

    # Manifest
    manifest_path = output_path / 'conv_manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"  {manifest_path}")

    # Summary
    num_grouped = sum(1 for c in convs if c.is_grouped)
    total_weights = sum(e['weight_size'] + e['bias_size'] for e in code_gen.weight_entries)
    print(f"\nSummary:")
    print(f"  Standard convolutions: {len(convs) - num_grouped}")
    print(f"  Grouped convolutions: {num_grouped}")
    print(f"  Total weights: {total_weights} elements ({total_weights * hw.IB_W // 8} bytes)")

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description='SAURIA ONNX Preprocessor v5 (with group convolution support)'
    )
    parser.add_argument('model', help='Path to ONNX model file')
    parser.add_argument('-o', '--output', default='./sauria_generated',
                       help='Output directory')
    parser.add_argument('-hw', '--hardware', default='FP16_8x16',
                       choices=list(HW_CONFIGS.keys()),
                       help='Hardware configuration')
    parser.add_argument('--sauria-path', default=None,
                       help='Path to SAURIA Python modules (for real config generation)')
    parser.add_argument('--list-hw', action='store_true',
                       help='List available hardware configurations')
    
    args = parser.parse_args()
    
    if args.list_hw:
        print("Available hardware configurations:")
        for name, hw in HW_CONFIGS.items():
            print(f"  {name}: {hw.X_dim}x{hw.Y_dim} PE array")
        return
  
    process_onnx_model(
        args.model,
        args.hardware,
        args.output,
        args.sauria_path,
    )


if __name__ == '__main__':
    main()
