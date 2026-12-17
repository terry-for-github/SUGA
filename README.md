# SUGA

**Scene graph guidance for spatially controllable image generation**

[中文说明](docs/zh.md) · [Model details](docs/method.md) · [Gallery](docs/gallery.md)

## When the bird faces the wrong way

![Janus-Pro-7B outputs for two prompts. All six kingfishers face left, including the three requested to face right.](assets/kingfisher.png)

Both [prompts](docs/gallery.md) describe a kingfisher on a mossy branch. The second group asks for the branch on the left and the bird facing right. **All three birds still face left.**

A box can specify where a bird sits. Its orientation needs a separate instruction. SUGA explores how to give users explicit control over both placement and directed relationships.

## One scene, two edits

Can a user change **which butterfly the cat watches**, then move that butterfly without losing the gaze relation?

![SUGA workflow and two edits. A language instruction changes the gaze target from B1 to B2. Dragging B2 changes its box while keeping that edge.](assets/workflow.png)

Start with a reference image or a first draft generated from a prompt. The user edits a **target scene graph** with stable object IDs, boxes and directed relations. Once the user confirms the layout, the original prompt and edited graph guide generation. The resulting image can start another round.

## How the graph guides generation

![SUGA architecture. Understanding, multi-turn graph editing and generation.](assets/gaze-architecture.png)

The design uses a shared Transformer for reading the scene and predicting image codes. The two paths exchange a graph with persistent instance IDs.

| Stage | Code | Interface |
|---|---|---|
| Ground the scene | [SGMA](suga/sgma.py) | Link projected CLIP or SigLIP patches to objects in a supplied graph and pack visual, scene and text tokens. |
| Edit the target | [Editor](examples/editor.html) | Update a relation endpoint or a box. Export normalized coordinates on the square canvas. |
| Encode the target | [SG-MCP](suga/prompter.py) | Encode each object and each ordered triple separately, then combine them with the original prompt. |
| Check the edits | [CPU test](tests/test_target.py) | Verify that switching between same-class objects changes the triple token even when their names match. |

The [token interfaces](docs/method.md) currently stop at the shared backbone inputs. The [gallery](docs/gallery.md) shows original Janus-Pro outputs.

## Try the two edits

[Download the offline editor](examples/editor.html) using GitHub’s **Download raw file** button and open it in a browser. Submit the prefilled instruction, drag B2 above the cat, then expand the graph data.

The editor uses preset objects and Chinese command shortcuts. Choose **导出场景图** to save the current graph. Compare [initial](examples/gaze/initial.json), [redirected](examples/gaze/redirect.json) and [moved](examples/gaze/move.json) states.

To check the exported graphs on CPU, run the following from the repository root.

~~~bash
python -m pip install torch numpy scipy
python -m unittest discover -s tests -p test_target.py -v
~~~

**What changes?** Switching the gaze changes the relation token while all three object tokens stay fixed. Moving B2 then changes both its object token and the relation token.

[Run the visual encoders](docs/method.md#try-it-locally) · [GQA baseline](docs/baseline.json)
