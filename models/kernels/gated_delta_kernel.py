
import torch
import triton
import triton.language as tl

@triton.jit
def gated_delta_rule_fwd_kernel(
    q_ptr, k_ptr, v_ptr, beta_ptr, g_ptr,
    o_ptr, s_ptr,
    B, H, T, DK, DV,
    stride_q_b, stride_q_h, stride_q_t, stride_q_d,
    stride_k_b, stride_k_h, stride_k_t, stride_k_d,
    stride_v_b, stride_v_h, stride_v_t, stride_v_d,
    stride_beta_b, stride_beta_h, stride_beta_t,
    stride_g_b, stride_g_h, stride_g_t,
    stride_o_b, stride_o_h, stride_o_t, stride_o_d,
    BLOCK_SIZE: tl.constexpr
):
    """
    Fused kernel for Gated Delta Rule forward pass.
    
    Equations:
    S_t = g_t * S_{t-1} + beta_t * (v_t - S_{t-1}^T k_t) k_t^T
    o_t = S_t^T q_t
    
    Grid: (B * H)
    Each block handles one head of one sequence.
    """
    pid = tl.program_id(0)
    batch_idx = pid // H
    head_idx = pid % H
    
    # Pointers to current head
    # q, k: (B, H, T, DK)
    # v: (B, H, T, DV)
    # beta, g: (B, H, T)
    
    q_ptr_curr = q_ptr + batch_idx * stride_q_b + head_idx * stride_q_h
    k_ptr_curr = k_ptr + batch_idx * stride_k_b + head_idx * stride_k_h
    v_ptr_curr = v_ptr + batch_idx * stride_v_b + head_idx * stride_v_h
    beta_ptr_curr = beta_ptr + batch_idx * stride_beta_b + head_idx * stride_beta_h
    g_ptr_curr = g_ptr + batch_idx * stride_g_b + head_idx * stride_g_h
    o_ptr_curr = o_ptr + batch_idx * stride_o_b + head_idx * stride_o_h
    
    # Initialize state S (DK, DV)
    # We store S in registers or shared memory? 
    # DK=64, DV=64 => 4096 elements. Fits in registers/SRAM.
    # We use a 2D block for S? No, Triton handles loops.
    
    # Range for DK and DV
    offs_k = tl.arange(0, DK)
    offs_v = tl.arange(0, DV)
    
    # Initialize S to zeros
    # S[i, j] corresponds to S[k_idx, v_idx]
    # We can't keep full S in registers if it's too big, but 64x64 is small enough for modern GPUs
    # However, triton.jit limitations might apply. 
    # Let's try to flatten S or use implicit broadcasting.
    
    # Actually, 64x64 = 4096 floats = 16KB. Registers per thread is limited.
    # We might need to tile the DV dimension if DV is large.
    # For now assuming DK=DV=64.
    
    # Accumulator for S: (DK, DV)
    # We need to use tl.zeros but Triton array construction is tricky in loops
    # WORKAROUND: We assume DK and DV are small enough (tested with 64)
    # But we can't fully unroll 4096 elements in registers easily without high register pressure.
    
    # Simplified approach: Tiled implementation?
    # Since we are processing typically 1 independent sequence per block, we can't tile across blocks easily.
    # 
    # BUT, actually, standard implementations (like linear attention) tile the Q dimension (T) 
    # and compute chunk-wise.
    # However, this is an RNN-like recurrence. RNNs are sequential along T.
    # 
    # Let's try loading S into registers.
    # S = tl.zeros((DK, DV), dtype=tl.float32) 
    
    # Actually, for "Gated DeltaNet", the state update is:
    # S = g * S + beta * (v - S^T k) * k^T
    # This involves matrix-vector prod S^T k.
    
    # To make this fast in Triton, usually we tile the V dimension if it's large.
    # Here DV=64, DK=64.
    
    S = tl.zeros((DK, DV), dtype=tl.float32)
    
    for t in range(T):
        # Load k_t, v_t, q_t, beta_t, g_t
        k_t = tl.load(k_ptr_curr + t * stride_k_t + offs_k) # (DK,)
        v_t = tl.load(v_ptr_curr + t * stride_v_t + offs_v) # (DV,)
        q_t = tl.load(q_ptr_curr + t * stride_q_t + offs_k) # (DK,)
        beta_t = tl.load(beta_ptr_curr + t * stride_beta_t) # scalar
        g_t = tl.load(g_ptr_curr + t * stride_g_t)        # scalar
        
        # Apply gate to S
        # S = S * g_t
        # Since g_t is scalar here (or vector in some variants, here scalar per head-step),
        # Wait, in the Python code: g_t = gk_c[:, :, t].exp() -> (B, H). Scalar per head.
        S = S * g_t
        
        # Compute S^T k
        # (DK, DV)^T @ (DK,) -> (DV,)
        # sum_k S[k, v] * k[k]
        St_k = tl.sum(S * k_t[:, None], axis=0) # (DV,)
        
        # Delta: v - St_k
        v_minus = v_t - St_k
        
        # Update S
        # S += beta * (v - S^T k) * k^T
        # S[k, v] += beta * v_minus[v] * k[k]
        update = (beta_t * k_t[:, None]) * v_minus[None, :]
        S = S + update
        
        # Output: o_t = q^T S => S^T q (since S is DKxDV)
        # q (DK,)
        # sum_k S[k, v] * q[k]
        o_t = tl.sum(S * q_t[:, None], axis=0) # (DV,)
        
        # Store o_t
        tl.store(o_ptr_curr + t * stride_o_t + offs_v, o_t)

def gated_delta_rule_fwd(q, k, v, beta, g):
    # Shapes: (B, H, T, DK/DV)
    B, H, T, DK = q.shape
    _, _, _, DV = v.shape
    
    o = torch.empty_like(v)
    
    # Grid
    grid = (B * H,)
    
    # Helper to check contiguity or strides? 
    # Triton handles strides.
    
    gated_delta_rule_fwd_kernel[grid](
        q, k, v, beta, g,
        o, None, # S not stored output
        B, H, T, DK, DV,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        beta.stride(0), beta.stride(1), beta.stride(2),
        g.stride(0), g.stride(1), g.stride(2),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_SIZE=64 # unused
    )
    return o

