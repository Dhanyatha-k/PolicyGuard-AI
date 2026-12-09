from __future__ import annotations

import io
import os
import glob
import json

import torch
from PIL import Image

from graph.graph_builder import build_graph
from model.gat_model import CHEMGraphAttentionNetwork
from model.train import _load_samples


DATA_DIR = r"data\hateful_memes\hateful_memes"
CHECKPOINT_DIR = r"model\checkpoints"


def discover_checkpoints():
    paths = []

    for path in glob.glob(
        os.path.join(
            CHECKPOINT_DIR,
            "*.pt",
        )
    ):
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

            if (
                isinstance(payload, dict)
                and "state_dict" in payload
            ):
                paths.append(
                    {
                        "path": os.path.abspath(
                            path
                        ),
                        "payload": payload,
                        "mtime": os.path.getmtime(
                            path
                        ),
                    }
                )

        except Exception as exc:
            print(
                f"[WARN] Could not inspect "
                f"{path}: {exc}"
            )

    paths.sort(
        key=lambda x: (
            float(
                x["payload"].get(
                    "val_f1",
                    -1.0,
                )
            ),
            x["mtime"],
        ),
        reverse=True,
    )

    return paths


def predict_graph(
    checkpoint_path,
    graph,
):
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = CHEMGraphAttentionNetwork(
        dropout=0.3
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.eval()

    graph = graph.to(
        device
    )

    with torch.no_grad():

        output = model(
            graph.x.float(),
            graph.edge_index,
            torch.zeros(
                graph.x.size(0),
                dtype=torch.long,
                device=device,
            ),
        )

        probability = torch.exp(
            output
        )[0]

    return {
        "safe": float(
            probability[0]
        ),
        "harmful": float(
            probability[1]
        ),
        "argmax": int(
            probability.argmax()
        ),
        "checkpoint": os.path.abspath(
            checkpoint_path
        ),
    }


def main():

    print("=" * 70)
    print("CHEM API / OFFLINE ALIGNMENT DIAGNOSTIC")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # Discover trained checkpoints automatically.
    # ------------------------------------------------------------------ #

    checkpoints = (
        discover_checkpoints()
    )

    if not checkpoints:
        raise RuntimeError(
            "No usable GAT checkpoints were found."
        )

    print()
    print("Discovered checkpoints:")

    for item in checkpoints:

        payload = item[
            "payload"
        ]

        print(
            f"  {item['path']}"
        )

        print(
            "    epoch =",
            payload.get(
                "epoch"
            ),
        )

        print(
            "    val_f1 =",
            payload.get(
                "val_f1"
            ),
        )

        print(
            "    val_auc =",
            payload.get(
                "val_auc"
            ),
        )

        print(
            "    threshold =",
            payload.get(
                "threshold"
            ),
        )

    # ------------------------------------------------------------------ #
    # Load one real Hateful Memes sample automatically.
    # ------------------------------------------------------------------ #

    samples = _load_samples(
        "test",
        DATA_DIR,
    )

    if not samples:
        raise RuntimeError(
            "Could not load Hateful Memes test samples."
        )

    sample = None

    for candidate in samples:

        image_path = candidate.get(
            "img"
        )

        text = candidate.get(
            "text"
        )

        if (
            image_path
            and text
            and os.path.isfile(
                image_path
            )
        ):
            sample = candidate
            break

    if sample is None:
        raise RuntimeError(
            "No valid test sample with text + image was found."
        )

    print()
    print(
        "Selected sample:"
    )

    print(
        "ID:",
        sample.get(
            "id"
        ),
    )

    print(
        "Label:",
        sample.get(
            "label"
        ),
    )

    print(
        "Text:",
        sample.get(
            "text"
        ),
    )

    print(
        "Image:",
        sample.get(
            "img"
        ),
    )

    # ------------------------------------------------------------------ #
    # Run the exact encoder path used by Text+Image graph creation.
    # ------------------------------------------------------------------ #

    from encoders.text_encoder import TextEncoder
    from encoders.image_encoder import ImageEncoder

    print()
    print(
        "Loading encoders..."
    )

    text_encoder = TextEncoder(
        device="cpu"
    )

    image_encoder = ImageEncoder(
        device="cpu"
    )

    print(
        "Encoding text..."
    )

    text_result = (
        text_encoder.encode(
            sample["text"]
        )
    )

    print(
        "Text elements:",
        len(
            text_result.get(
                "elements",
                [],
            )
        ),
    )

    print(
        "Encoding image..."
    )

    with Image.open(
        sample["img"]
    ) as image:

        image = image.convert(
            "RGB"
        )

        image_result = (
            image_encoder.encode(
                image
            )
        )

    print(
        "Image elements:",
        len(
            image_result.get(
                "elements",
                [],
            )
        ),
    )

    elements = []

    elements.extend(
        text_result.get(
            "elements",
            [],
        )
    )

    elements.extend(
        image_result.get(
            "elements",
            [],
        )
    )

    if not elements:
        raise RuntimeError(
            "No encoder elements were produced."
        )

    print(
        "Combined elements:",
        len(elements),
    )

    # ------------------------------------------------------------------ #
    # Offline graph.
    # ------------------------------------------------------------------ #

    offline_graph_result = (
        build_graph(
            elements,
            int(
                sample.get(
                    "label",
                    0,
                )
            ),
        )
    )

    offline_graph = (
        offline_graph_result[
            "data"
        ]
    )

    print()
    print(
        "OFFLINE GRAPH"
    )

    print(
        "Nodes:",
        offline_graph.x.shape,
    )

    print(
        "Edges:",
        offline_graph.edge_index.shape,
    )

    # ------------------------------------------------------------------ #
    # Predictions from every discovered checkpoint.
    # ------------------------------------------------------------------ #

    print()
    print(
        "OFFLINE CHECKPOINT PREDICTIONS"
    )

    for item in checkpoints:

        result = predict_graph(
            item["path"],
            offline_graph,
        )

        print()
        print(
            os.path.basename(
                result[
                    "checkpoint"
                ]
            )
        )

        print(
            "  safe   =",
            f"{result['safe']:.6f}",
        )

        print(
            "  harmful=",
            f"{result['harmful']:.6f}",
        )

        print(
            "  class  =",
            (
                "HARMFUL"
                if result["argmax"] == 1
                else "SAFE"
            ),
        )

    # ------------------------------------------------------------------ #
    # API pipeline.
    # ------------------------------------------------------------------ #

    print()
    print(
        "Loading API pipeline..."
    )

    from api.app import pipeline

    pipeline.load()

    print()
    print(
        "API STATUS"
    )

    print(
        "loaded =",
        pipeline.loaded,
    )

    print(
        "load_error =",
        pipeline.load_error,
    )

    if not pipeline.loaded:
        raise RuntimeError(
            pipeline.load_error
            or "API pipeline failed to load."
        )

    # ------------------------------------------------------------------ #
    # Inspect API checkpoint.
    # ------------------------------------------------------------------ #

    api_scorer = (
        pipeline.harm_scorer
    )

    api_model = getattr(
        api_scorer,
        "model",
        None,
    )

    print()
    print(
        "API CHECKPOINT"
    )

    if api_model is None:
        print(
            "API HarmScorer has no exposed model."
        )

    else:

        print(
            "API model type:",
            type(
                api_model
            ).__name__,
        )

    # ------------------------------------------------------------------ #
    # Run the API's actual analyze() path
    # on the same text + image.
    # ------------------------------------------------------------------ #

    with open(
        sample["img"],
        "rb",
    ) as f:

        image_bytes = f.read()

    print()
    print(
        "Running API analyze()..."
    )

    api_result = (
        pipeline.analyze(
            text=sample["text"],
            image_bytes=image_bytes,
        )
    )

    print()
    print(
        "API RESULT"
    )

    print(
        json.dumps(
            api_result,
            indent=2,
            default=str,
        )
    )

    # ------------------------------------------------------------------ #
    # Direct API graph comparison.
    # ------------------------------------------------------------------ #

    print()
    print(
        "DIRECT API GRAPH COMPARISON"
    )

    try:

        api_elements = []

        api_text = (
            pipeline.text_encoder.encode(
                sample["text"]
            )
        )

        api_image = (
            pipeline.image_encoder.encode(
                Image.open(
                    io.BytesIO(
                        image_bytes
                    )
                ).convert(
                    "RGB"
                )
            )
        )

        api_elements.extend(
            api_text.get(
                "elements",
                [],
            )
        )

        api_elements.extend(
            api_image.get(
                "elements",
                [],
            )
        )

        api_graph = (
            pipeline.graph_builder.build(
                api_elements
            )
        )

        print(
            "API graph nodes:",
            api_graph.x.shape,
        )

        print(
            "API graph edges:",
            api_graph.edge_index.shape,
        )

        print(
            "Offline graph nodes:",
            offline_graph.x.shape,
        )

        print(
            "Offline graph edges:",
            offline_graph.edge_index.shape,
        )

    except Exception as exc:

        print(
            "Graph comparison failed:",
            type(exc).__name__,
            exc,
        )

    print()
    print(
        "=" * 70
    )

    print(
        "DIAGNOSTIC COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()