<div align="center">

![KineForge 2.1](assets/cover.jpg)

# KineForge 2.1

**A small VLA model for robots. Say what you want, the robot looks around, understands and walks there.**

![The robot walks to the object it was asked for](assets/demo.gif)

*Two rooms we picked because they worked. [Twelve in a row, mistakes included](https://huggingface.co/KineforgeLab/KineForge-2.1-Scout#twelve-rooms-in-a-row). Simulation only.*

[Play with the robot](https://huggingface.co/spaces/KineforgeLab/kineforge-walker) · [Scout](https://huggingface.co/KineforgeLab/KineForge-2.1-Scout) · [Ranger](https://huggingface.co/KineforgeLab/KineForge-2.1-Ranger) · [Report (PDF)](https://huggingface.co/spaces/KineforgeLab/README/resolve/main/report.pdf)

</div>

VLA stands for vision, language, action: multimodal AI that sees, reads and moves. We are KineForge AI-lab, and KineForge 2.1 is our latest model. **1.5B parameters in total.** Most of them are an open vision-language base that we keep frozen. The 0.8M on top are ours: they find the target, judge the distance and move the legs.

| Make it walk | Tell it where to go |
|---|---|
| [![A mouse clicks on the floor and the small robot walks there](assets/play-walker.webp)](https://huggingface.co/spaces/KineforgeLab/kineforge-walker) | [![The robot hears a sentence and walks to the thing](assets/play-tell.webp)](https://huggingface.co/spaces/KineforgeLab/tell-the-robot) |

**New:** [We trained a robot on things that do not exist](https://huggingface.co/spaces/KineforgeLab/things-that-do-not-exist), a short article with buttons to press.

## Try it

The weights are on Hugging Face. Open [Scout](https://huggingface.co/KineforgeLab/KineForge-2.1-Scout) or [Ranger](https://huggingface.co/KineforgeLab/KineForge-2.1-Ranger) there, log in and accept the license. Access opens at once. Then:

```bash
git clone https://github.com/illiaovcharenko1/kineforge && cd kineforge
pip install -r requirements.txt
hf auth login                      # once, with the account that accepted the license
python examples/point.py assets/room.png "it is too dark, turn on the light"
```

```python
from kineforge import VLA

model = VLA("kineforge-2.1")                        # Ranger, or "kineforge-2.1-scout"
turn, meters, sure = model(picture, "round toy")    # 256 x 256 RGB, 80 degree camera
```

The first run downloads an open vision-language model from its own authors, 4 to 5 GB.

## Two variants

| | **Scout** (Mode 2) | **Ranger** (Mode 1) | Guessing |
|---|---|---|---|
| Objects it was never shown | 87% (82 to 92) | **91%** (87 to 95) | 25% |
| Asked in English | 89% | **91%** | 25% |
| Asked in Russian, zero-shot: it was trained in English only | 85% | **92%** | 25% |
| Familiar furniture, new wording | **84%** (78 to 89) | 79% (73 to 85) | 25% |
| Fell over, never-shown objects | 0 of 450 | 0 of 450 | |
| Went to the wrong object | 51 of 450 | **38 of 450** | |
| Parameters | 1.5B | 1.5B | |
| Take it if | you prefer a base model under Apache 2.0 | you care most about things it has never seen | |

*On our site Ranger is Mode 1 and Scout is Mode 2. 150 simulated rooms, 3 trainings. In brackets: 95% interval over rooms. The intervals overlap, so treat small gaps with care.*

**Why never-shown objects?** A robot at home will keep meeting things nobody trained it on, so that is what we test.

## Trained on things that do not exist

![Finding never-shown objects after four different training sets](assets/diet.png)

One version saw nothing but random shapes in training: a bench with wings, a loaf with spikes. It still found real objects on still pictures in 72% (Scout) and 80% (Ranger) of cases. Mixed with real furniture, the invented shapes gave our best result. Extra rooms with real furniture came close, so we do not claim that invention beats practice.

## How it works

![Diagram](assets/how-it-works.png)

[`kineforge.py`](kineforge.py) is the whole model, under 200 lines. Walking is a separate small network, and you can [play with it in the browser](https://huggingface.co/spaces/KineforgeLab/kineforge-walker).

## Use it with your own robot

1. Mount a camera with an 80 degree field of view, or crop to it.
2. Call `model(picture, sentence)` about once a second.
3. Turn by `turn`, walk, look again. Stop with your own distance sensor.

It has not been tried on a physical robot yet. Do not use it as a safety function. If you try it on hardware, please open an issue and tell us how it failed.

## Who made this

[Illia Ovcharenko](https://www.linkedin.com/in/illia-ovcharenko-358271411), KineForge AI-lab, [Brightforge Software](https://brightforgesoft.fi), Finland. More on [Hugging Face](https://huggingface.co/KineforgeLab).

## License

**Open weights, not open source.** Our weights, code, texts and pictures come under the [KineForge Open Weights License 1.0](LICENSE).

| You want to | |
|---|---|
| use it for a personal project, study, teaching or non-commercial research | free |
| test it inside your company for up to 60 days | free |
| publish your own non-commercial version | free, with credit and under the same license |
| put it into a product, a service or paid work | ask us for a paid license: team@brightforge.ltd |
| re-upload our original weights | please don't, link to [the Hugging Face page](https://huggingface.co/KineforgeLab) instead |

The base model and the simulator have their own licenses, see [Licenses and credits](LICENSES.md). Ranger is built on NVIDIA Cosmos, see [NOTICE](NOTICE).

If you send a pull request, section 9 of the license applies: you keep your rights, and we may use your contribution under any license.
