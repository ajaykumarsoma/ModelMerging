"""
Model Merging — SLERP Interpolation Between Domain-Tuned GPT-2 Checkpoints
==========================================================================
Demonstrates model merging: combining two fine-tuned checkpoints via
Spherical Linear Interpolation (SLERP) to blend their capabilities
without any additional training.

Model merging is a key 2024/25 technique: instead of training a
multi-task model from scratch, practitioners fine-tune separate
specialist models then merge them. Tools like MergeKit (Charles
Goddard et al.) implement SLERP, TIES, DARE, and model soup.

Pipeline:
  1. Fine-tune GPT-2 Small on Domain A (literary: Shakespeare)        → model_A
  2. Fine-tune GPT-2 Small on Domain B (scientific: abstracts)         → model_B
  3. SLERP-merge at α ∈ {0.0, 0.25, 0.5, 0.75, 1.0}                  → model_α
  4. Evaluate domain PPL for both domains at each α

SLERP formula (per weight tensor):
  SLERP(W_A, W_B, α) = sin((1-α)θ)/sin(θ) · W_A + sin(αθ)/sin(θ) · W_B
  where θ = arccos( dot(W_A_norm, W_B_norm) )
  Falls back to LERP when sin(θ) ≈ 0 (nearly parallel weights).

Expected result: at α=0.5 the merged model achieves intermediate PPL
on both domains — a smooth capability interpolation with zero training.

M4 design:
  - Fine-tune with 100 steps each (batch=16, seq=32, MPS) ≈ 2 min total
  - SLERP merge: weight-tensor arithmetic on CPU, fast
  - PPL eval: batched MPS inference at each α
  - Total ≈ 5 min
"""
import os, copy, time
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, GPT2Tokenizer

DEVICE    = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEED      = 42; torch.manual_seed(SEED); np.random.seed(SEED)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

FT_STEPS  = 100
BATCH     = 16
SEQ_LEN   = 32
LR        = 3e-4
EVAL_BATCH = 16
N_EVAL    = 10
ALPHAS    = [0.0, 0.25, 0.5, 0.75, 1.0]

# ── Corpora ───────────────────────────────────────────────────────────────────
LITERARY = [
    "To be or not to be, that is the question, whether tis nobler in the mind to suffer the slings and arrows of outrageous fortune.",
    "All the world's a stage and all the men and women merely players, they have their exits and their entrances.",
    "What light through yonder window breaks, it is the east and Juliet is the sun, arise fair sun and kill the envious moon.",
    "Friends Romans countrymen lend me your ears, I come to bury Caesar not to praise him.",
    "The quality of mercy is not strained, it droppeth as the gentle rain from heaven upon the place beneath.",
    "We are such stuff as dreams are made on and our little life is rounded with a sleep.",
    "Good night good night parting is such sweet sorrow that I shall say good night till it be morrow.",
    "There is nothing either good or bad but thinking makes it so, for there is nothing either good or bad.",
    "The course of true love never did run smooth, love looks not with the eyes but with the mind.",
    "O what a noble mind is here overthrown, the courtier's soldier's scholar's eye tongue sword.",
    "Neither a borrower nor a lender be, for loan oft loses both itself and friend.",
    "This above all to thine own self be true and it must follow as the night the day.",
    "Brevity is the soul of wit and tediousness the limbs and outward flourishes.",
    "One may smile and smile and be a villain at least I'm sure it may be so in Denmark.",
    "Doubt thou the stars are fire doubt that the sun doth move but never doubt I love.",
    "The lady doth protest too much methinks and thus conscience does make cowards of us all.",
    "What's in a name that which we call a rose by any other name would smell as sweet.",
    "Now is the winter of our discontent made glorious summer by this son of York.",
    "To thine own self be true and thou canst not then be false to any man goodnight.",
    "We know what we are but know not what we may be for there is nothing good or bad.",
] * 3

SCIENCE = [
    "The mitochondrial dysfunction was characterised using confocal microscopy and western blot analysis.",
    "Spectroscopic analysis revealed hydroxyl radicals during photocatalytic degradation of organic pollutants.",
    "The proposed algorithm achieves O(n log n) complexity on the benchmark dataset for classification.",
    "Gene expression profiling identified seventeen differentially expressed genes in tumour samples.",
    "Transmission electron microscopy confirmed core-shell nanoparticles with twelve nanometre diameter.",
    "The thermodynamic model predicted phase transitions in binary alloy systems at 1200 Kelvin.",
    "RNA sequencing revealed distinct transcriptional signatures associated with immune checkpoint blockade.",
    "Finite element analysis demonstrated superior fatigue resistance of the composite structure.",
    "Kinetic parameters were determined using stopped-flow spectrophotometry at physiological pH.",
    "Density functional theory predicted a bandgap of 2.3 electronvolts for the perovskite compound.",
    "The cohort study enrolled 4872 participants to assess cardiovascular risk in type 2 diabetes.",
    "Molecular dynamics simulations revealed preferential binding at the allosteric enzyme site.",
    "The copolymer exhibits glass transition temperature of 87 degrees and enhanced thermal stability.",
    "Single-cell sequencing identified seven distinct populations in the murine cerebral cortex.",
    "The catalytic cycle was elucidated using in situ X-ray absorption spectroscopy under conditions.",
    "Comparative genomics revealed conserved regulatory elements across twelve vertebrate species.",
    "The hydrogel scaffold promoted chondrogenic differentiation of mesenchymal stem cells in vitro.",
    "Longitudinal imaging demonstrated progressive grey matter reduction in frontal temporal regions.",
    "The photovoltaic device achieved power conversion efficiency of 19.4 percent under illumination.",
    "Mass spectrometry confirmed post-translational modifications on the recombinant protein sample.",
] * 3

print("=" * 58)
print("Model Merging — SLERP Interpolation")
print("=" * 58)
print(f"\n  Domain A: literary (Shakespeare style)")
print(f"  Domain B: scientific (abstract style)")
print(f"  FT steps: {FT_STEPS} per domain  |  SLERP α: {ALPHAS}")
print(f"  Device  : {DEVICE}")

tokeniser = GPT2Tokenizer.from_pretrained("gpt2")
tokeniser.pad_token = tokeniser.eos_token

def tokenise(corpus):
    text = " ".join(corpus)
    return tokeniser(text, return_tensors="pt")["input_ids"][0]

lit_ids = tokenise(LITERARY)
sci_ids = tokenise(SCIENCE)

def get_batch(ids):
    ix = torch.randint(len(ids) - SEQ_LEN - 1, (BATCH,))
    x = torch.stack([ids[i:i+SEQ_LEN] for i in ix]).to(DEVICE)
    return x

@torch.no_grad()
def eval_ppl(model, ids):
    model.eval()
    losses = []
    for _ in range(N_EVAL):
        x = get_batch(ids)
        logits = model(x).logits
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            x[:, 1:].reshape(-1))
        losses.append(loss.item())
    model.train()
    return float(np.exp(np.mean(losses)))

def fine_tune(base_model, ids, steps, label):
    model = copy.deepcopy(base_model).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR)
    for step in range(1, steps + 1):
        x = get_batch(ids)
        logits = model(x).logits
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print(f"  [{label}] step {step} | loss={loss.item():.4f}")
    return model.cpu()

# ── Fine-tune both domain models ──────────────────────────────────────────────
print("\nLoading GPT-2 Small...")
base = GPT2LMHeadModel.from_pretrained("gpt2")
base.eval()

print(f"\n── Fine-tuning Domain A (literary) ──────────────────")
model_A = fine_tune(base, lit_ids, FT_STEPS, "LIT")

print(f"\n── Fine-tuning Domain B (scientific) ────────────────")
model_B = fine_tune(base, sci_ids, FT_STEPS, "SCI")

# ── SLERP merge ────────────────────────────────────────────────────────────────
def slerp_tensor(w_a, w_b, alpha):
    """SLERP between two tensors treated as vectors."""
    orig_shape = w_a.shape
    a = w_a.float().flatten()
    b = w_b.float().flatten()
    na = a / (a.norm() + 1e-8)
    nb = b / (b.norm() + 1e-8)
    dot = (na * nb).sum().clamp(-1, 1)
    theta = dot.acos()
    sin_theta = theta.sin()
    if sin_theta.abs() < 1e-6:
        return ((1 - alpha) * a + alpha * b).reshape(orig_shape)
    return ((torch.sin((1-alpha)*theta)/sin_theta) * a +
            (torch.sin(alpha*theta)/sin_theta) * b).reshape(orig_shape)

def slerp_models(model_a, model_b, alpha):
    merged = copy.deepcopy(model_a)
    sd_a = model_a.state_dict()
    sd_b = model_b.state_dict()
    sd_m = {}
    for key in sd_a:
        wa, wb = sd_a[key].float(), sd_b[key].float()
        if wa.dim() >= 2:
            sd_m[key] = slerp_tensor(wa, wb, alpha).to(sd_a[key].dtype)
        else:
            sd_m[key] = ((1-alpha)*wa + alpha*wb).to(sd_a[key].dtype)
    merged.load_state_dict(sd_m)
    return merged

print("\n── Evaluating SLERP merges ───────────────────────────")
lit_ppls, sci_ppls = [], []
for alpha in ALPHAS:
    merged = slerp_models(model_A, model_B, alpha).to(DEVICE)
    merged.eval()
    lit_ppl = eval_ppl(merged, lit_ids)
    sci_ppl = eval_ppl(merged, sci_ids)
    lit_ppls.append(lit_ppl); sci_ppls.append(sci_ppl)
    print(f"  α={alpha:.2f} | lit_ppl={lit_ppl:.1f}  sci_ppl={sci_ppl:.1f}")
    del merged

# Reference points
base.eval()
base_m = base.to(DEVICE)
base_lit = eval_ppl(base_m, lit_ids)
base_sci = eval_ppl(base_m, sci_ids)
model_A_m = model_A.to(DEVICE); model_A_m.eval()
model_B_m = model_B.to(DEVICE); model_B_m.eval()
a_lit = eval_ppl(model_A_m, lit_ids); a_sci = eval_ppl(model_A_m, sci_ids)
b_lit = eval_ppl(model_B_m, lit_ids); b_sci = eval_ppl(model_B_m, sci_ids)
print(f"\n  Base   : lit={base_lit:.1f}  sci={base_sci:.1f}")
print(f"  Model A: lit={a_lit:.1f}  sci={a_sci:.1f}")
print(f"  Model B: lit={b_lit:.1f}  sci={b_sci:.1f}")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot(ALPHAS, lit_ppls, "o-", lw=2, color="#2563eb", label="Literary PPL", ms=7)
ax.plot(ALPHAS, sci_ppls, "s-", lw=2, color="#dc2626", label="Scientific PPL", ms=7)
ax.axhline(a_lit, color="#2563eb", ls="--", lw=1, alpha=0.6, label=f"Model A lit: {a_lit:.0f}")
ax.axhline(b_sci, color="#dc2626", ls="--", lw=1, alpha=0.6, label=f"Model B sci: {b_sci:.0f}")
ax.set_xlabel("SLERP α  (0=Model A / literary, 1=Model B / scientific)")
ax.set_ylabel("Perplexity")
ax.set_title("Domain PPL vs SLERP α\nSmooth capability interpolation", fontsize=10)
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(lit_ppls, sci_ppls, "o-", lw=2, color="#7c3aed", ms=8, zorder=5)
for i, a in enumerate(ALPHAS):
    ax.annotate(f"α={a}", (lit_ppls[i], sci_ppls[i]),
                textcoords="offset points", xytext=(6, 4), fontsize=9)
ax.scatter([a_lit], [a_sci], s=150, color="#2563eb", zorder=6, label=f"Model A (α=0)")
ax.scatter([b_lit], [b_sci], s=150, color="#dc2626", zorder=6, label=f"Model B (α=1)")
ax.scatter([base_lit], [base_sci], s=150, color="grey", marker="*", zorder=6, label="Base GPT-2")
ax.set_xlabel("Literary PPL"); ax.set_ylabel("Scientific PPL")
ax.set_title("Capability Trade-off Frontier\n(lower-left = better on both domains)", fontsize=10)
ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig.suptitle(f"Model Merging — SLERP(Model_A, Model_B, α)\n"
             f"α=0.5 blends capabilities without training  |  {FT_STEPS} FT steps  |  {DEVICE}",
             fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "model_merging.png"), dpi=150, bbox_inches="tight")
plt.close(fig); print("\n  Saved -> model_merging.png")

print()
print("=" * 58)
print("EXPERIMENT COMPLETE")
print("=" * 58)
print(f"  Base  : lit_ppl={base_lit:.1f}  sci_ppl={base_sci:.1f}")
print(f"  Model A (α=0): lit={a_lit:.1f}  sci={a_sci:.1f}")
print(f"  Model B (α=1): lit={b_lit:.1f}  sci={b_sci:.1f}")
for a, lp, sp in zip(ALPHAS, lit_ppls, sci_ppls):
    print(f"  SLERP α={a:.2f} : lit={lp:.1f}  sci={sp:.1f}")
print(f"\nPlots -> {PLOTS_DIR}/")
