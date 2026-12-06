//! fused_args_embed — the CUDA-free host fill for the PREFILL embed window.
//!
//! Geometry mirror of `rustgpu/src/kernels/fused.rs` (the engine crate does not
//! link that crate, so the numbers are duplicated deliberately and asserted,
//! never inferred): one blob of `D_MAX * ARG_STRIDE = 96 * 64 = 6144` u64 words,
//! stage `SID` owning the disjoint window `[SID*64, SID*64+64)`. The prefill
//! band is `P_FIRST = P_EMBED = 37` .. `P_LAST = P_MOE_SHDOWN = 63`
//! (fused.rs:1079-1113), so `P_EMBED` is blob words 2368..2431.
//!
//! # The word map, taken from the device source
//!
//! W14/G-EMB re-anchor: every `fused_st_embed.rs` cite below was re-grepped
//! from disk on the W14 base (consts `A_PRE_*` :415/:417/:419/:423, unclaimed
//! note :424, `run_pre` :551 with its four operand reads at :555-558, the
//! `PRE_ROWS` mirror :447 and its row-half test :589, `refuse_stamp_pre` :474,
//! `poison_pre` :494).
//!
//! | word | off | device const | `run_pre` expression | meaning |
//! |---|---|---|---|---|
//! | 2368 | 0 | `A_PRE_TABLE` (:415) | `cx.ap::<u8>(A_PRE_TABLE)` (:555) | `embed_tokens`, bf16 [248320][2560] |
//! | 2369 | 1 | `A_PRE_TOKS` (:417) | `cx.ap::<i32>(A_PRE_TOKS)` (:556) | `d_tok_bank`, this chunk's token ids |
//! | 2370 | 2 | `A_PRE_RES` (:419) | `cx.ap::<f32>(A_PRE_RES)` (:557) | `b.res`, f32 [T][4][2560] residual rows |
//! | 2371 | 3 | `A_PRE_W` (:423) | `cx.a64(A_PRE_W)` (:558) | `w`, the REAL row count of THIS chunk |
//!
//! THE LAW: exactly these four words are written. Words 2372..2431 are
//! `UNCLAIMED by this stage` (`fused_st_embed.rs:424`) and stay zero after the
//! clear; a word that the device does not read must not be stamped, because the
//! REFUSE-IF-ZERO contract is that a zero IS the refusal signal.
//!
//! F5 NARROWS THAT SENTENCE TO THE DEVICE: a zero window is the kernel's
//! refusal, never the host's answer. All four words here HAVE producers in the
//! served tree — the three pointers come from `native_engine.rs::pre_inputs_embed`
//! (`:17332`, literal `:17355-17358`, fields `PrefillEmbedInputs` at
//! `fused_args.rs:2954-2958`) and word 3 is the seam's own chunk count
//! (`fused_args.rs:3331`, range-checked by the caller at
//! `native_engine.rs:18140-18142`) — so an unarmed struct can only mean a LOST
//! producer, and
//! `fill_fused_args_embed_pre` now traps by name instead of uploading zeros.
//! The census that guards the seam, `prefill_panicking_operand_gaps`
//! (`fused_args.rs:3196`), lists `ple.*` and `moe.*` and NOT `inp.embed.*`,
//! so window 37's arm law is enforced in THIS file or nowhere — which is exactly
//! why the silent-zero arm below was a FAIL, not a design.
//!
//! THE 2368 DOUBLE-PROPOSAL (NEEDS-LEAD; the colliding writer lives in
//! `fused_args_ffn.rs`, not in my file): word 2368 is `A_PRE_TABLE` for the
//! device (`fused_st_embed.rs:415`, dereferenced at `:555`) and row A stamps it
//! per chunk. W12-INTEGRATE closed the old claim omission this paragraph used
//! to describe: `PREFILL_WORD_CLAIMS` now names ALL FOUR window-37 words with
//! row A's fill as their producer (the `(P_EMBED, 0..=3, "A_PRE_*", P_PRE_EMBED)`
//! tuples, `fused_args.rs:1452-1469`), so the seam grades 2368 as a claimed,
//! produced word. What still collides is `fused_args_ffn::A_NBOUND_COMPOSED ==
//! 2368` (`fused_args_ffn.rs:520-521`, writer `stamp_composed_n_bound`
//! `:536-544`, `#[allow(dead_code)]` pending COMPOSE.md S5): one word cannot
//! have two owners, and a composed LAUNCH TOTAL parked where `run_pre`
//! dereferences a bf16 table base is the C4 defect inverted — a count is never
//! a pointer, and the stage's own null test would pass on one. Only the lead
//! can retarget `A_NBOUND_COMPOSED` into real padding (or retire the dead
//! writer) before wiring S5; row A does not cede 2368. The reserve scan stays
//! blind to this write because it runs at build, before any chunk fill.
//!
//! Word 1024 (`A_DONE`, `fused_st_embed.rs:95-96` = `ROUTER_SID * ARG_STRIDE`,
//! i.e. SID 16 word 0) IS read by this stage — by `refuse_stamp_pre` (:474), on
//! the refusal path only — but it belongs to the router's own window, so this
//! fill NEVER writes it. The prefill `done` counter does not travel as a kernel
//! parameter: `Ctx` carries only `bx/tid/dt/wt/args/aux` (fused.rs:846-859) and
//! the stamp reads its base out of the blob, so window 37 is only honest if
//! window 16 word 0 is armed by its own owner (`fused_args.rs::ORCHESTRATOR_WRITES`,
//! :1059). See the lead note in the brief.
//!
//! `w` is a per-chunk stamp, never a constant (`fused_st_embed.rs:420-422`:
//! "A per-launch stamp, never a constant: a tail chunk of 3 tokens still runs
//! the 16-row program, it just has 3 live rows"). The caller hands the fill a
//! fresh operand struct per chunk; nothing here bakes `PRE_W` into a written
//! word — `PRE_W` appears only as the upper bound of the arm check.

/// U64 slots per stage window (`fused.rs:754`).
const ARG_STRIDE: usize = 64;
/// Stage-window count the blob is sized for (`fused.rs:1055`).
const D_MAX: usize = 96;
/// Frozen blob size in u64 words: 96 * 64 = 6144 = 48 KB (`fused.rs:759`).
pub(crate) const BLOB_U64: usize = D_MAX * ARG_STRIDE;
/// `P_EMBED` = 37, the first prefill band SID and the twin of decode `S_EMBED`
/// = 0 (`fused.rs:1079`, mirrored by `fused_st_embed.rs:419`).
pub(crate) const P_EMBED: usize = 37;
/// `PRE_W` = 16, the legacy padded row count (`fused.rs:1564`, `PRE_ROWS`).
pub(crate) const PRE_W: u64 = 16;
/// Maximum Wide-`W` prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.1).
pub(crate) const PRE_W_MAX: u64 = 2048;

pub(crate) const EP_W0: usize = 0; // 2368 embed_tokens table base
pub(crate) const EP_W1: usize = 1; // 2369 d_tok_bank (this chunk's ids)
pub(crate) const EP_W2: usize = 2; // 2370 b.res rows
pub(crate) const EP_W3: usize = 3; // 2371 w, real rows of THIS chunk

/// Every word `run_pre` dereferences inside window 37, in blob coordinates.
/// A mirror of the device's `A_PRE_*` consts; `embed_pre_read_words` and the
/// write census in `test` are graded against it.
pub(crate) const EMBED_PRE_WRITE_WORDS: [usize; 4] = [
    P_EMBED * ARG_STRIDE + EP_W0,
    P_EMBED * ARG_STRIDE + EP_W1,
    P_EMBED * ARG_STRIDE + EP_W2,
    P_EMBED * ARG_STRIDE + EP_W3,
];

const _: () = assert!(BLOB_U64 == 6144 && ARG_STRIDE == 64 && D_MAX == 96);
const _: () = assert!(P_EMBED == 37, "P_EMBED is not the BRIEF-P1 2.4 id");
const _: () = assert!(
    P_EMBED * ARG_STRIDE == 2368,
    "window 37 is not words 2368..2431"
);
const _: () = assert!(
    (P_EMBED + 1) * ARG_STRIDE <= BLOB_U64,
    "window 37 runs off the blob"
);
/// The mirror of `fused.rs:1133` `pub const PRE_W: u32 = 16;`, pinned the way
/// the three asserts above pin the window arithmetic. `PRE_W` is the ONLY bound
/// `stage_armed()` checks a chunk count against, and the device checks the same
/// word against its own `PRE_ROWS` (`fused_st_embed.rs:447`, refused at :589),
/// so a drifted mirror here would silently arm a window the kernel refuses.
const _: () = assert!(PRE_W == 16, "the PRE_W mirror moved off fused.rs:1133");
const _: () = assert!(PRE_W_MAX == 2048, "Wide-W prefill chunk width pinned to 2048");

/// One slot of one stage window, with the containment invariant asserted:
/// `sid*ARG_STRIDE + off` can never land in a neighbouring stage's block.
#[inline]
fn set(blob: &mut [u64; BLOB_U64], sid: usize, off: usize, v: u64) {
    debug_assert!(
        off < ARG_STRIDE,
        "embed prefill fill: offset {off} leaves the window"
    );
    let slot = sid * ARG_STRIDE + off;
    debug_assert_eq!(
        slot / ARG_STRIDE,
        sid,
        "embed prefill fill: slot crosses windows"
    );
    debug_assert!(
        slot < BLOB_U64,
        "embed prefill fill: slot {slot} past the blob"
    );
    blob[slot] = v;
}

/// The 64-word `P_EMBED` window as a mutable slice.
#[inline]
fn pre_window_mut(blob: &mut [u64; BLOB_U64], sid: usize) -> &mut [u64] {
    debug_assert_eq!(
        sid, P_EMBED,
        "embed prefill fill: this module owns window 37 only"
    );
    let lo = sid * ARG_STRIDE;
    &mut blob[lo..lo + ARG_STRIDE]
}

/// The four plain values `run_pre` reads. Fields are `u64`/counts only: no
/// `&NativeModel`, no allocation, no GPU call, because the caller resolves the
/// device pointers (and the per-chunk row count) itself and this file must stay
/// testable on a machine with no GPU.
pub(crate) struct EmbedPreOperands {
    /// 0 — `embed_tokens` bf16 [VOCAB][HIDDEN], the same table the m=1 leg
    /// reaches through `dt[48]` and the prefill leg reads at
    /// `fused_st_embed.rs:415`/`:555`.
    pub(crate) d_embed_table: u64,
    /// 1 — `d_tok_bank` i32, the chunk's token ids (`:417`/`:556`).
    pub(crate) d_tok_bank: u64,
    /// 2 — `b.res` f32 [T][4][2560], the residual bank rows this stage writes
    /// (`:419`/`:557`).
    pub(crate) d_res: u64,
    /// 3 — `w`, the real row count of the chunk this image is installed for,
    /// 1..=PRE_W. Supplied per chunk by the caller; a tail chunk of 3 tokens
    /// stamps 3 (`:423`/`:558`).
    pub(crate) n_row: u64,
}

impl EmbedPreOperands {
    /// The ARM LAW, stated against the served tree: the three pointers are
    /// dereferenced by `run_pre` (`fused_st_embed.rs:555-557`, refused by its
    /// null arm) and a `w` outside 1..=PRE_ROWS is the device's own row-half
    /// refuse (:589), so `false` names what the kernel WOULD refuse. It is no
    /// longer a legal host input: every one of these values has a producer
    /// (`native_engine.rs::pre_inputs_embed` :17332/:17355-17358 for the three
    /// pointers, `fused_args.rs:3331` for `w`, whose range the caller already
    /// bails on at `native_engine.rs:18140-18142`), so `false` can only mean a
    /// LOST producer, and the fill below traps by name rather than uploading
    /// the zero (F5).
    pub(crate) fn stage_armed(&self) -> bool {
        self.d_embed_table != 0
            && self.d_tok_bank != 0
            && self.d_res != 0
            && self.n_row >= 1
            && self.n_row <= PRE_W_MAX
    }

    /// Names of every operand the stage dereferences that is still zero, in
    /// field order — the pure-list pattern of `GdnFusedOperands::missing_operands`.
    pub(crate) fn missing_operands(&self) -> Vec<&'static str> {
        let mut miss = Vec::new();
        for (name, v) in [
            ("d_embed_table", self.d_embed_table),
            ("d_tok_bank", self.d_tok_bank),
            ("d_res", self.d_res),
        ] {
            if v == 0 {
                miss.push(name);
            }
        }
        if self.n_row < 1 || self.n_row > PRE_W_MAX {
            miss.push("n_row");
        }
        miss
    }
}

/// The plain-value builder. `w` is a parameter, never a constant: one call per
/// prefill chunk, with that chunk's live row count.
pub(crate) fn embed_pre_operands(
    d_embed_table: u64,
    d_tok_bank: u64,
    d_res: u64,
    w: usize,
) -> EmbedPreOperands {
    EmbedPreOperands {
        d_embed_table,
        d_tok_bank,
        d_res,
        n_row: w as u64,
    }
}

/// The words `run_pre` dereferences in window 37, in blob coordinates.
pub(crate) fn embed_pre_read_words() -> [usize; 4] {
    EMBED_PRE_WRITE_WORDS
}

/// Fill the `P_EMBED` = 37 window of the prefill args image (words 2368..2431).
///
/// Deterministic clear of the whole window FIRST, then the four words the device
/// reads (`fused_st_embed.rs:555-558`). An unarmed struct does NOT upload a zero
/// band: it TRAPS BY NAME, with the window left cleared so no stale stamp of a
/// previous chunk escapes either. `run_pre`'s REFUSE-IF-ZERO and
/// `refuse_stamp_pre` (:474) stay the device's own half of the law — this fill
/// simply refuses to be the side that hands a lost producer to it, because F5
/// grades a silent zero FAIL and the seam's census
/// (`fused_args.rs::prefill_panicking_operand_gaps`, :3196) names `ple.*`
/// and `moe.*` but never `inp.embed.*`, so nothing outside this file checks it.
///
/// NOTHING outside window 37 is touched. In particular word 1024 (`A_DONE`, the
/// router window's own stamp base that `refuse_stamp_pre` reads at :474 on the
/// refusal path) is never written here; arming it is SID 16's owner's job
/// (`fused_args.rs::ORCHESTRATOR_WRITES`, :1059), which is also why a
/// `d_res == 0` chunk could never be loud on the device: `poison_pre` returns
/// at `fused_st_embed.rs:494` when its pointer is null.
pub(crate) fn fill_fused_args_embed_pre(blob: &mut [u64; BLOB_U64], ops: &EmbedPreOperands) {
    pre_window_mut(blob, P_EMBED).fill(0);
    if !ops.stage_armed() {
        // F5: the zero IS the device's refusal, so the host may not be the one
        // that ships it. Naming the fields is the point of trapping here:
        // the alternative is a boot that "succeeds" on stale `b.res` rows.
        panic!(
            "P_EMBED (SID 37, blob words 2368..2431) refuses to arm this prefill chunk: {:?} \
             has no value, and all four words are DEREFERENCED by `fused_st_embed::run_pre` \
             (`A_PRE_TABLE` :555, `A_PRE_TOKS` :556, `A_PRE_RES` :557) or range-checked by it \
             (`A_PRE_W` :558, :589). A zero there is a LOST PRODUCER, not a survivable refusal: \
             with `d_res` null `poison_pre` writes no NaN (`fused_st_embed.rs:494`) and the \
             stamp half needs SID 16 word 1024 (`:474`), which this fill never arms \
             (`fused_args.rs:1059` `ORCHESTRATOR_WRITES`). Fix the producers \
             (`native_engine.rs::pre_inputs_embed` :17332/:17355-17358 for the pointers, \
             `fused_args.rs:3331` for `w`); the same named-operand refusal as rows B and G \
             (`fused_args.rs::prefill_panicking_operand_gaps`, :3196). Window 37 stays cleared.",
            ops.missing_operands()
        );
    }
    debug_assert!(
        ops.missing_operands().is_empty(),
        "embed prefill fill: the arm check passed while its operand list still names {:?}",
        ops.missing_operands()
    );
    set(blob, P_EMBED, EP_W0, ops.d_embed_table);
    set(blob, P_EMBED, EP_W1, ops.d_tok_bank);
    set(blob, P_EMBED, EP_W2, ops.d_res);
    set(blob, P_EMBED, EP_W3, ops.n_row);

    // THE CENSUS RUNS WHERE THE SERVED IMAGE IS BUILT, in the SHIPPED build,
    // not only in `mod tests` and not behind `debug_assert!`. W14/G-EMB: the
    // check below used to be a `debug_assert!`, which compiles to NOTHING in
    // release — the served tree is exactly the build with no
    // `debug_assertions`, so the census was silent where it mattered (F5: an
    // unenforced guard is a silent route). It graded against the device's own
    // list: consts at `fused_st_embed.rs:415/:417/:419/:423`, read in `run_pre`
    // at :555-558. The four words `run_pre` dereferences carry the caller's
    // values, and every other word of window 37 is still the zero the clear
    // left, because a zero IS the refusal signal (:424 "Words `PRE_BASE + 4
    // ..= PRE_BASE + 63` are UNCLAIMED by this stage") while an unclaimed
    // non-zero word is exactly the C4 silent-no-op shape — or, with the FFN
    // double-proposal open, `A_NBOUND_COMPOSED` stamping a COUNT into 2368
    // before S5 is wired. Either way the fill now stops the boot by name.
    let reads = embed_pre_read_words();
    let stamped: [u64; 4] = [ops.d_embed_table, ops.d_tok_bank, ops.d_res, ops.n_row];
    assert!(
        reads
            .iter()
            .enumerate()
            .all(|(i, &word)| word == P_EMBED * ARG_STRIDE + i
                && blob[word] == stamped[i]
                && blob[word] != 0)
            && (P_EMBED * ARG_STRIDE + reads.len()..P_EMBED * ARG_STRIDE + ARG_STRIDE)
                .all(|word| blob[word] == 0),
        "P_EMBED census: window 37's non-zero words must be EXACTLY the {} words `run_pre` \
         dereferences ({reads:?}), got {:?}",
        reads.len(),
        &blob[P_EMBED * ARG_STRIDE..P_EMBED * ARG_STRIDE + ARG_STRIDE],
    );
}
