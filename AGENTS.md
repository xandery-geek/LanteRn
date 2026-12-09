# Agent Instructions

## Python Environment

- Use the Conda environment `lvr` for Python work.

## Hugging Face Downloads and Proxy

- The shell may set `HTTP_PROXY` and `HTTPS_PROXY` to `http://127.0.0.1:7890`.
- That proxy can reach `huggingface.co`, but it does not reach Hugging Face large-file CDN hosts such as `cdn-lfs*.hf.co` and `transfer.xethub.hf.co`.
- Because of this, dataset and model-weight downloads may stall at `0 bytes` indefinitely when the proxy variables are inherited.
- For Hugging Face dataset/model download processes, unset proxy variables for that command only:

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python <download script>
```

- Direct access is expected to run at about `1.2 MB/s`.
- If a proxy is still needed for other hosts, setting `NO_PROXY=hf.co,huggingface.co,xethub.hf.co` also works.

## Practical Defaults

- Do not install or download dependencies into another Python environment unless explicitly requested.
- For commands that may download Hugging Face datasets or weights, use the `lvr` interpreter and the proxy-unset pattern above.
- Do not run commands that change git state unless the user explicitly asks. This covers `git add`, `git rm`, `git mv`, `git commit`, `git reset`, `git checkout` / `git restore`, `git stash`, `git rebase`, and `git push`.
- Staging is not a harmless convenience: it merges your edits into whatever the user already had staged and destroys the boundary they were reviewing, which git cannot reconstruct afterwards.
- Read-only git commands need no permission: `git status`, `git log`, `git diff`, `git show`.
- Edit files in the working tree and report what changed. Leave staging and committing to the user.

## Comments

- Default to no comment. Write one only when its absence would let someone change the code into something wrong.
- Never restate the code, narrate a change, or justify a decision. That belongs in the commit message.
- When warranted, one line stating the constraint.

## Testing and Production Code

- Run only tests that directly cover the current change. Do not run the full test suite unless the user explicitly requests it.
- When developing or modifying code, keep tests proportionate to the change. Do not over-design tests or add unnecessary test cases.
- Do not change real runtime code just to make tests easier to write or pass.
- Tests should exercise the production behavior and setup. If a test uses shortcuts such as bypassing constructors, monkeypatching internals, or calling private helpers, keep any required scaffolding inside the test instead of adding fallback or compatibility logic to production code.

## Model And Training Code Changes

### Config-Driven Experiments

- Training and evaluation scripts should not need edits every time a model adds an experimental constructor parameter.
- Treat `model.base_model` as the checkpoint/model path and `model.model_class` as script or registry metadata; do not forward those keys into model constructors.
- Convert script-owned fields such as `model.torch_dtype` when needed, then forward the remaining `model:` keys as model kwargs.
- New experiment knobs should usually be added to YAML configs and the model implementation, not hard-coded into train/eval script argument lists.

### Trainable Parameter Initialization

- When adding new trainable modules or parameters to a pretrained model, explicitly consider the `from_pretrained` missing-key initialization path.
- Bare `nn.Parameter` fields are not covered by Transformers' default `_init_weights`; either place parameters inside standard modules such as `nn.Linear`/`nn.Embedding`, or implement/reset them explicitly in the model's `_init_weights` path.
- After adding new trainable parameters, verify their values after `from_pretrained(...)` and after PEFT wrapping when applicable. Check finiteness, expected scale, and expected initialization behavior.
