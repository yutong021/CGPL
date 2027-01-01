<h1 align="center">Code-Guided Policy Learning</h1>

<p align="center">
  Yaoyutong&nbsp;Shen<sup>1</sup>&ensp;
  <a href="https://wudi7012.github.io/">Di&nbsp;Wu</a><sup>3</sup>&ensp;
  <a href="https://sssssteve.github.io/">Dongchen&nbsp;Zheng</a><sup>1,2</sup>&ensp;
  Jiahui&nbsp;Chen<sup>1,2</sup>&ensp;
  <a href="https://scholar.google.com/citations?user=6EUWPYQAAAAJ">Feiran&nbsp;You</a><sup>1</sup>&ensp;
  <a href="https://agentic-intelligence-lab.org/members/jiayu-chen.html">Jiayu&nbsp;Chen</a><sup>1,2</sup>&ensp;
  <a href="https://hongyangdu.github.io/">Hongyang&nbsp;Du</a><sup>1</sup>
  <br>
  <sub>¹&nbsp;The&nbsp;University&nbsp;of&nbsp;Hong&nbsp;Kong &ensp; ²&nbsp;INFIFORCE &ensp; ³&nbsp;Tongji&nbsp;University</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.46251">Paper (arXiv)</a>
  &nbsp;·&nbsp;
  <a href="https://yutong021.github.io/CGPL/">Project Page</a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/yutong021/CGPL-DexJoCo" title="DexJoCo interaction logs and checkpoints">Hugging Face</a>
</p>

<p align="center">
  <img src="assets/teaser.svg" width="100%" alt="A coding agent refines a Python teacher to train a visual policy in simulation. The deployed policy hangs a mug, collects pens and sorts cubes.">
</p>

## Installation

Use Python 3.11 and a separate environment for each simulator. Clone the repository,
then follow the steps for [DexJoCo](#dexjoco) or [EmbodiedSWE](#embodiedswe) from the repository root.

```bash
git clone https://github.com/yutong021/CGPL.git
cd CGPL
```

### DexJoCo

```bash
git submodule update --init --depth 1 -- thirdparty/dexjoco
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dexjoco]'
cgpl-run --help
```

CGPL sets `MUJOCO_GL=egl` unless you have already set it. On macOS, run
`export MUJOCO_GL=cgl` before starting DexJoCo. For headless software rendering
on Linux, install OSMesa and set `MUJOCO_GL=osmesa`. When using EGL, check
the EGL index (`--egl-device`) separately from the CUDA device (`--device`).
DexJoCo defaults to 24 rollout processes and can use a second pool for selection.
Use `--procs 4` to reduce the worker count.

### EmbodiedSWE

Use Linux, an RTX-capable NVIDIA GPU and `uv`. The
[upstream installer](https://github.com/EmbodiedSWE/EmbodiedSWE/blob/67f44e8a2ca51c3e133867e5e669377778e8f97d/scripts/bootstrap_isaaclab_5_1.sh)
installs Isaac Sim 5.1 and Isaac Lab 2.3.2. It accepts the Isaac Sim EULA during
its import check. Review the terms and proceed only if you agree.

```bash
git submodule update --init --depth 1 -- thirdparty/EmbodiedSWE
bash thirdparty/EmbodiedSWE/scripts/bootstrap_isaaclab_5_1.sh
source thirdparty/EmbodiedSWE/.venv/bin/activate
python -m pip install -e '.[embodiedswe]'
export OMNI_KIT_ACCEPT_EULA=YES
```

Scene assets download on demand to `.cache/embodiedswe-assets/` or `COSIGEN_ASSET_DIR`.
The default is 150 parallel environments. If you reduce `envs` in the
[task configuration](cgpl/configs/embodiedswe.yaml), also lower `opd.slots` to fit.
Make sure the CUDA and Vulkan indices refer to the same physical GPU.

## Run a task

Training defaults to CUDA. Review the [training budget](cgpl/configs/default.yaml)
and use a new `--name` when changing settings.

Install the Codex CLI and sign in. Agent calls can incur charges, and generated
teachers run as Python code outside the agent sandbox.
CGPL runs Codex with `danger-full-access` by default, so use an isolated environment.

The following command asks the coding agent to write a teacher for `hammer_nail`.
CGPL trains a student and lets the agent revise the teacher at most once.

```bash
cgpl-run --bench dexjoco --task hammer_nail --rounds 1 --name agent
```

Outputs go to `runs/<benchmark>/<task>/<name>/`. Rerunning the same command
reuses completed stages. An interrupted student training stage restarts at round 0.

## Acknowledgements

CGPL is built on [DexJoCo](https://github.com/brave-eai/dexjoco),
[EmbodiedSWE](https://github.com/EmbodiedSWE/EmbodiedSWE),
[MuJoCo](https://github.com/google-deepmind/mujoco), and
[Isaac Sim](https://github.com/isaac-sim/IsaacSim).
We thank the teams behind these projects for sharing their work.

## Citation

```bibtex
@misc{shen2026codeguidedpolicylearning,
      title={Code-Guided Policy Learning},
      author={Yaoyutong Shen and Di Wu and Dongchen Zheng and Jiahui Chen and Feiran You and Jiayu Chen and Hongyang Du},
      year={2026},
      eprint={2612.46251},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.46251},
}
```

## License

CGPL is released under the [MIT License](LICENSE).
[DexJoCo](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/LICENSE),
[EmbodiedSWE](https://github.com/EmbodiedSWE/EmbodiedSWE/blob/67f44e8a2ca51c3e133867e5e669377778e8f97d/LICENSE)
and other third-party software and assets retain their own licenses.
