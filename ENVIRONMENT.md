# Optional evaluation dependencies

Start with the [Windows setup](README.md#setup). Use Python 3.13 and keep the scoring dependencies separate from the CUDA environment. The three files pin the distributions installed in each target directory. Use empty targets on first installation.

~~~powershell
foreach ($name in 'eval-suite','eval-bleurt','eval-java') {
    uv pip install --python .venv/Scripts/python.exe --no-deps --target ".cache/$name" -r "requirements-$name.txt"
    if ($LASTEXITCODE) { throw "Install failed for $name" }
}
~~~

The benchmark suite uses PyArrow and COCO metrics. METEOR uses the local Java runtime. BLEURT uses its own Transformers version. Supply the MATEA BLEURT-20-pt conversion locally under .cache/eval-models/BLEURT-20-pt with config.json, spm.model and model.safetensors. This conversion uses gelu_new and a sequence length of 512. See [evaluation](V2_EVALUATION.md) for the inputs and scoring protocol.

## Optional QLoRA stage

Install the [CUDA fast path](README.md#optional-cuda-acceleration-for-the-decoder) before the pilot. The historical protocol in [QLORA96.md](QLORA96.md) requires 18 committed LoRA epochs, the eligible candidate bundles, their validation reports and matching source and data signatures. An early exit or missing parent will block this stage.

Run qlora_base.py to verify and finalize the parent, then qlora_load.py for a synthetic load check. Launch qlora_start.py with the resulting report path under runs/qlora96/load. Review the pilot before passing --full with the same report. Run these scripts through the PowerShell wrapper with the python subcommand. Each stage writes its own local outputs. Reproducing a particular historical score also requires matching the original data selection and parent artifacts.
