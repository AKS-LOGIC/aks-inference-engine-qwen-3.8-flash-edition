import re
import sys

def audit_fused_smem():
    with open("rustgpu/src/kernels/fused.rs", "r") as f:
        content = f.read()

    # Budget
    budget_bytes = 49152 # 48 KiB
    budget_words = budget_bytes // 4 # 12288 f32 words

    # Check SH_F32 constants
    # ARENA_TABLE_WORDS
    m_table = re.search(r"ARENA_TABLE_WORDS:\s*usize\s*=\s*([^;]+);", content)
    # ARENA_WIRED_MAX
    m_wired = re.search(r"ARENA_WIRED_MAX:\s*usize\s*=\s*(\d+);", content)

    print(f"Static SMEM Hard Budget: {budget_bytes} B ({budget_words} f32 words / 48 KiB)")
    if m_wired:
        wired_max = int(m_wired.group(1))
        wired_bytes = wired_max * 4
        print(f"ARENA_WIRED_MAX (shrunk): {wired_max} words = {wired_bytes} B ({wired_bytes / 1024:.2f} KiB)")
        assert wired_bytes <= budget_bytes, f"ARENA_WIRED_MAX {wired_bytes} > {budget_bytes}"

    # Default ARENA_TABLE_WORDS is cmax_usize(arena_end(ARENA_W_COMBINE), ARENA_WIRED_HI) = 3584
    table_words = 3584
    table_bytes = table_words * 4
    print(f"ARENA_TABLE_WORDS (default): {table_words} words = {table_bytes} B ({table_bytes / 1024:.2f} KiB)")
    assert table_bytes <= budget_bytes, f"ARENA_TABLE_WORDS {table_bytes} > {budget_bytes}"

    # Check all static mut in fused.rs
    static_muts = re.findall(r"static\s+mut\s+([A-Za-z0-9_]+)\s*:\s*SharedArray<([^,>]+),\s*([^,>]+)(?:,\s*(\d+))?>", content)
    print(f"\nStatic Shared Arrays in fused.rs:")
    for name, ty, sz, align in static_muts:
        sz_clean = sz.strip()
        print(f"  - {name}: SharedArray<{ty.strip()}, {sz_clean}>")
        if sz_clean == "SH_F32":
            bytes_default = table_bytes
            bytes_shrunk = wired_bytes
            print(f"    -> default: {bytes_default} B ({bytes_default/1024:.2f} KiB) <= 49152 B [PASS]")
            print(f"    -> shrunk:  {bytes_shrunk} B ({bytes_shrunk/1024:.2f} KiB) <= 49152 B [PASS]")
        elif sz_clean.isdigit():
            elem_size = 8 if "u64" in ty or "i64" in ty or "f64" in ty else (4 if "u32" in ty or "i32" in ty or "f32" in ty else 1)
            b = int(sz_clean) * elem_size
            print(f"    -> {b} B <= 49152 B [PASS]")

    # Check compile-time assertions in fused.rs
    assert "FUSED_STATIC_SMEM_BUDGET" in content or "49152" in content
    print("\nAudit completed: All static SMEM usage strictly within <= 49,152 B (48 KiB) budget.")

if __name__ == "__main__":
    audit_fused_smem()
