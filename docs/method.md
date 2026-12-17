# Architecture

![Shared backbone design and editable target graph](../assets/gaze-architecture.png)

The upper path consumes an image, text and a supplied graph. The middle row tracks successive edits to one graph. The lower path combines the confirmed graph with the original prompt. The generated image can start a new round. Both paths produce input embeddings. The shared Transformer and visual decoder in this diagram describe the intended integration. [Original module diagram](../assets/overall.png).

## Replay the butterfly edits

The [editor](../examples/editor.html) exports the same schema validated by [validate](../suga/metrics.py). Pixel boxes on the 756 × 480 illustration map to a 384 × 244 image with 70 pixels of padding above and below. The JSON stores normalized corners on the padded square.

1. [Initial](../examples/gaze/initial.json) links the cat to B1.
2. [Redirect](../examples/gaze/redirect.json) changes only the object ID in the relation.
3. [Move](../examples/gaze/move.json) changes only the B2 box.

Use `router(text, target=graph, embed=embed)` for the illustrated generation path. Supply reference features separately with `visual`. The [CPU test](../tests/test_target.py) checks the three exported states and their tokens.

## SGMA · Scene Graph Message Aggregator

![SGMA](../assets/sgma.png)

The [vision tower](../suga/vision.py) supplies CLIP or SigLIP patches. [SceneEncoder](../suga/sgma.py) takes one image, a supplied graph and text embeddings. Boxes use normalized `xmin, ymin, xmax, ymax` coordinates after padding or cropping.

1. Drop the CLIP class token or keep all SigLIP patches. Project the patches in raster order to obtain **V**.
2. Embed each object and predicate. Connect subject → predicate → object. Add two-way links between patches and every box containing their center.
3. Aggregate incoming messages with degree normalization and residual graph convolutions. Gather the updated patches as **S** and return **[V, S, T]**, where **T** contains the text embeddings.

### Inside the understanding graph

![Fox inside a cup, with patch membership and directed relations](../assets/scene-graph.png)

Patch [7, 6] connects to both the fox and the cup. The [manual annotations](../examples/fox.json) yield 139 memberships across 113 distinct patches. [Graph builder](../suga/sgma.py)

## SG-MCP · Scene Graph Multimodal-Conditioned Prompter

![SG-MCP](../assets/mc-sgp.png)

The [router](../suga/prompter.py) combines text and visual features through parallel attention. A learned latent replaces missing visual input.

- **Edited graph.** Each object token sums its label embedding and projected box. Each relation token combines the ordered subject, predicate and object features. The decoder uses these tokens as queries and prepends the resulting scene tokens to the original text.
- **No supplied graph.** Learned slots predict classes and boxes. Ordered slot pairs predict predicates. The router averages outgoing predicate probabilities excluding self-pairs, then fuses them with slot features and text descriptions.

Both paths return embeddings. To compare two exported graphs, run the scorer from the repository root.

~~~bash
python -m suga score examples/gaze/initial.json examples/gaze/redirect.json
~~~

The boxes stay fixed while the gaze target changes. All three objects match at IoU 0.5, and the directed triple changes.

## Try it locally

~~~bash
python -m pip install torch numpy scipy pillow matplotlib
python -m suga.figure
python -m suga.visualize
~~~

These commands plot patch assignments without downloading weights. The next commands run the [visual encoder](../suga/vision.py) and check the model interfaces.

~~~bash
python -m pip install torchvision transformers==4.38.2
python demo.py
python -m unittest discover -s tests -v
~~~

The offline demo uses tiny random CLIP and SigLIP models. Each produces 196 visual and 196 scene tokens at 224 × 224. With seven text tokens the packed shape is [1, 399, 64]. Use `python demo.py --pretrained clip` or `--pretrained siglip` to load a pretrained tower. The graph layers and demo text embeddings remain randomly initialized.
