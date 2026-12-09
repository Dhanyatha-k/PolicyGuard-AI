"""
CHEM FastAPI inference service.

Exposes the full Compositional Harm Emergence Modeling pipeline over HTTP:

    POST /analyze   multipart form (text?, image?, audio?, video?) -> full verdict
    GET  /health    liveness + model-load status

Design notes
------------
* All models are loaded exactly once at process startup.
* Policy semantics come from policy/policy_config.json.
* Text + Image requests use the newly trained TextImageFusionModel.
* Audio and Video continue using their existing CHEM branches.
* The existing GAT remains available for non Text+Image-only requests.
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
import traceback
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from utils.config import (
    get_coefficient,
    get_policy_clause,
    load_policy_config,
)


def _is_exculpatory(text: Optional[str]) -> bool:
    """Return True if text contains a configured exculpatory keyword."""

    if not text:
        return False

    cfg = load_policy_config()

    keywords = cfg.get(
        "exculpatory_keywords",
        {},
    ).get(
        "keywords",
        [],
    )

    lower = text.lower()

    return any(
        kw in lower
        for kw in keywords
    )


def _policy_clause_from_elements(
    elements: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Recover a policy clause from encoder-produced policy-category nodes.

    This is used when the Text + Image fusion model is the score-producing
    model. The fusion classifier predicts the harm probability but does not
    itself predict a policy category, so category evidence comes from the
    encoder metadata.
    """

    best_category: Optional[str] = None
    best_confidence = -1.0

    for element in elements:

        category = element.get(
            "policy_category"
        )

        if not category:
            continue

        try:
            confidence = float(
                element.get(
                    "confidence",
                    0.0,
                )
            )
        except (TypeError, ValueError):
            confidence = 0.0

        if confidence > best_confidence:

            best_confidence = confidence
            best_category = category

    if not best_category:
        return None

    clause = get_policy_clause(
        best_category
    )

    return clause if isinstance(clause, dict) else None


def _fusion_triggered_elements(
    elements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Return encoder elements carrying an explicit harmful signal.

    Used for the Text + Image fusion explanation path.
    """

    triggered: List[Dict[str, Any]] = []

    for element in elements:

        if bool(
            element.get(
                "harmful_signal",
                False,
            )
        ):
            triggered.append(
                element
            )

    return triggered


def _fusion_explanation(
    fusion_result: Dict[str, Any],
    policy_clause: Optional[Dict[str, Any]],
    triggered: List[Dict[str, Any]],
) -> str:
    """
    Build a transparent explanation for the trained Text + Image model.

    The fusion classifier itself does not expose GAT attention weights, so
    we do not claim that SHAP/GNNExplainer explain the fusion decision.
    """

    harmful_probability = float(
        fusion_result.get(
            "harmful_probability",
            0.0,
        )
    )

    threshold = float(
        fusion_result.get(
            "threshold",
            0.0,
        )
    )

    if isinstance(
        policy_clause,
        dict,
    ):
        policy_title = policy_clause.get(
            "title",
            "the configured policy",
        )
    else:
        policy_title = "the configured policy"

    if triggered:

        evidence_labels: List[str] = []

        for element in triggered:

            label = element.get(
                "full_label"
            ) or element.get(
                "label"
            )

            if label:
                evidence_labels.append(
                    str(label)
                )

        unique_labels = list(
            dict.fromkeys(
                evidence_labels
            )
        )

        if unique_labels:

            evidence_text = "; ".join(
                unique_labels[:3]
            )

            return (
                "The Text + Image fusion model combined the "
                "base text and image representations. "
                f"The harmful probability was "
                f"{harmful_probability:.4f}, with a model "
                f"decision threshold of {threshold:.4f}. "
                f"Encoder evidence associated the content "
                f"with {policy_title}. "
                f"Relevant detected elements include: "
                f"{evidence_text}."
            )

    return (
        "The Text + Image fusion model combined the "
        "base text and image representations. "
        f"The harmful probability was "
        f"{harmful_probability:.4f}, with a model "
        f"decision threshold of {threshold:.4f}."
    )


# ---------------------------------------------------------------------------
# Pipeline singleton
# ---------------------------------------------------------------------------

class CHEMPipeline:
    """
    End-to-end CHEM inference pipeline.

    Models are loaded once and reused across requests.
    """

    def __init__(self) -> None:

        self.loaded = False

        self.load_error: Optional[str] = None

        self.text_encoder = None
        self.image_encoder = None
        self.audio_encoder = None
        self.video_encoder = None

        self.graph_builder = None
        self.harm_scorer = None

        self.shap_explainer = None
        self.gnn_explainer = None
        self.report_generator = None

        self._fuse = None

        # Newly trained Text + Image fusion model.
        self.text_image_fusion = None

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Construct and cache every model exactly once.
        """

        try:

            print(
                "[CHEM][api] Loading models "
                "(one-time startup)..."
            )

            # Heavy imports are intentionally lazy.
            from encoders.text_encoder import TextEncoder
            from encoders.image_encoder import ImageEncoder
            from encoders.audio_encoder import AudioEncoder
            from encoders.video_encoder import VideoEncoder

            from graph.graph_builder import (
                ContentCompositionGraphBuilder
            )

            from model.harm_scorer import (
                HarmScorer,
                fuse_modality_scores,
            )

            from model.text_image_fusion_inference import (
                TextImageFusionInference
            )

            from explainability.shap_explainer import (
                SHAPExplainer
            )

            from explainability.gnn_explainer import (
                GNNExplainerWrapper
            )

            from explainability.report_generator import (
                ReportGenerator
            )

            # ----------------------------------------------------------
            # Encoders
            # ----------------------------------------------------------

            self.text_encoder = TextEncoder()

            self.image_encoder = ImageEncoder()

            self.audio_encoder = AudioEncoder(
                text_encoder=self.text_encoder
            )

            self.video_encoder = VideoEncoder(
                image_encoder=self.image_encoder
            )

            self.graph_builder = (
                ContentCompositionGraphBuilder()
            )

            # ----------------------------------------------------------
            # Existing CHEM GAT
            # ----------------------------------------------------------

            model_path = os.environ.get(
                "CHEM_MODEL_PATH",
                os.path.join(
                    "model",
                    "checkpoints",
                    "best_gat.pt",
                ),
            )

            library_path = os.environ.get(
                "CHEM_LIBRARY_PATH",
                os.path.join(
                    "harm_pattern_library",
                    "library.json",
                ),
            )

            self.harm_scorer = HarmScorer(
                model_path=model_path,
                library_path=library_path,
            )

            self._fuse = fuse_modality_scores

            # ----------------------------------------------------------
            # Newly trained Text + Image fusion model
            #
            # The inference wrapper reads:
            #   - model weights
            #   - training-only scaler statistics
            #   - validation-selected threshold
            # ----------------------------------------------------------

            self.text_image_fusion = (
                TextImageFusionInference()
            )

            # ----------------------------------------------------------
            # Existing GAT explainers
            # ----------------------------------------------------------

            gat = getattr(
                self.harm_scorer,
                "model",
                None,
            )

            self.shap_explainer = (
                SHAPExplainer(gat)
                if gat is not None
                else None
            )

            self.gnn_explainer = (
                GNNExplainerWrapper(gat)
                if gat is not None
                else None
            )

            self.report_generator = (
                ReportGenerator()
            )

            self.loaded = True

            print(
                "[CHEM][api] All models loaded. "
                "Service ready."
            )

        except Exception as exc:

            self.load_error = (
                f"{type(exc).__name__}: {exc}"
            )

            print(
                "[CHEM][api] Model load FAILED: "
                f"{self.load_error}"
            )

            traceback.print_exc()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def analyze(
        self,
        text: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        audio_path: Optional[str] = None,
        video_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run CHEM inference on any subset of modalities.

        Text + Image:
            Uses the newly trained TextImageFusionModel.

        Other modality combinations:
            Continue through the existing CHEM GAT/modality-fusion path.
        """

        if not self.loaded:

            raise RuntimeError(
                "CHEM models are not loaded: "
                f"{self.load_error or 'unknown error'}"
            )

        elements: List[
            Dict[str, Any]
        ] = []

        modality_scores: Dict[
            str, float
        ] = {}

        # Keep encoder results available because the new fusion model
        # needs the base TextEncoder and ImageEncoder embeddings.
        text_result: Optional[
            Dict[str, Any]
        ] = None

        image_result: Optional[
            Dict[str, Any]
        ] = None

        # --------------------------------------------------------------
        # Text
        # --------------------------------------------------------------

        if text:

            print(
                "[CHEM][api] Encoding text..."
            )

            text_result = (
                self.text_encoder.encode(
                    text
                )
            )

            elements.extend(
                _reindex(
                    text_result.get(
                        "elements",
                        [],
                    ),
                    "text",
                    len(elements),
                )
            )

            modality_scores[
                "text"
            ] = float(
                text_result.get(
                    "harm_score",
                    0.0,
                )
            )

        # --------------------------------------------------------------
        # Image
        # --------------------------------------------------------------

        if image_bytes is not None:

            print(
                "[CHEM][api] Encoding image..."
            )

            from PIL import Image

            pil = Image.open(
                io.BytesIO(
                    image_bytes
                )
            ).convert(
                "RGB"
            )

            image_result = (
                self.image_encoder.encode(
                    pil
                )
            )

            elements.extend(
                _reindex(
                    image_result.get(
                        "elements",
                        [],
                    ),
                    "image",
                    len(elements),
                )
            )

            modality_scores[
                "image"
            ] = float(
                image_result.get(
                    "harm_score",
                    0.0,
                )
            )

        # --------------------------------------------------------------
        # Audio
        # --------------------------------------------------------------

        if audio_path is not None:

            print(
                "[CHEM][api] Encoding audio..."
            )

            audio_result = (
                self.audio_encoder.encode(
                    audio_path
                )
            )

            elements.extend(
                _reindex(
                    audio_result.get(
                        "elements",
                        [],
                    ),
                    "audio",
                    len(elements),
                )
            )

            modality_scores[
                "audio"
            ] = float(
                audio_result.get(
                    "harm_score",
                    0.0,
                )
            )

        # --------------------------------------------------------------
        # Video
        # --------------------------------------------------------------

        if video_path is not None:

            print(
                "[CHEM][api] Encoding video..."
            )

            video_result = (
                self.video_encoder.encode(
                    video_path
                )
            )

            elements.extend(
                _reindex(
                    video_result.get(
                        "elements",
                        [],
                    ),
                    "video",
                    len(elements),
                )
            )

            modality_scores[
                "video"
            ] = float(
                video_result.get(
                    "harm_score",
                    0.0,
                )
            )

        # --------------------------------------------------------------
        # No input
        # --------------------------------------------------------------

        if not elements:

            return {
                "harm_score": 0.0,
                "verdict": "SAFE",
                "policy_clause": None,
                "triggered_category": None,
                "triggered_elements": [],
                "nodes": [],
                "edges": [],
                "explanation": (
                    "No content was provided "
                    "to analyse."
                ),
                "cross_modal_flag": False,
                "shap_scores": [],
                "modality_scores": {},
                "fusion_model_used": False,
                "text_image_fusion": None,
            }

        # --------------------------------------------------------------
        # Text + Image fusion
        #
        # IMPORTANT:
        # Only use the trained fusion model when BOTH base modalities
        # are actually present.
        # --------------------------------------------------------------

        fusion_result: Optional[
            Dict[str, Any]
        ] = None

        fusion_used = False

        if (
            text_result is not None
            and image_result is not None
            and self.text_image_fusion is not None
        ):

            print(
                "[CHEM][api] Running trained "
                "Text + Image fusion model..."
            )

            fusion_result = (
                self.text_image_fusion
                .predict_from_encoder_results(
                    text_result,
                    image_result,
                )
            )

            fusion_used = True

            print(
                "[CHEM][api] Text + Image fusion "
                f"harm_probability="
                f"{fusion_result['harmful_probability']:.4f} "
                f"threshold="
                f"{fusion_result['threshold']:.4f} "
                f"verdict="
                f"{fusion_result['verdict']}"
            )

        # --------------------------------------------------------------
        # Existing graph construction
        #
        # We still construct the CCG because it remains useful for:
        #   - node/edge output
        #   - GAT fallback
        #   - audio/video combinations
        # --------------------------------------------------------------

        print(
            "[CHEM][api] Building Content "
            "Composition Graph..."
        )

        graph = self.graph_builder.build(
            elements
        )

        # --------------------------------------------------------------
        # Existing GAT scoring
        # --------------------------------------------------------------

        print(
            "[CHEM][api] Scoring graph..."
        )

        score = self.harm_scorer.score(
            graph
        )

        graph_score = float(
            score.get(
                "harm_score",
                0.0,
            )
        )

        # --------------------------------------------------------------
        # Exculpatory context
        # --------------------------------------------------------------

        if _is_exculpatory(text):

            factor = get_coefficient(
                "exculpatory_dampening_factor"
            )

            for mod in (
                "image",
                "video",
            ):

                if mod in modality_scores:

                    modality_scores[
                        mod
                    ] = (
                        modality_scores[
                            mod
                        ]
                        * factor
                    )

        # --------------------------------------------------------------
        # Existing dynamic modality fusion
        # --------------------------------------------------------------

        fused = (
            self._fuse(
                modality_scores
            )
            if self._fuse
            else {
                "fused_score": graph_score,
                "cross_modal_flag": False,
            }
        )

        fused_score = float(
            fused.get(
                "fused_score",
                0.0,
            )
        )

        cross_modal_flag = bool(
            fused.get(
                "cross_modal_flag",
                False,
            )
        )

        # --------------------------------------------------------------
        # Decide which scoring path is primary.
        #
        # Text + Image only:
        #   use the newly trained fusion model.
        #
        # Text + Image + Audio/Video:
        #   keep the trained Text + Image score and allow the existing
        #   modality fusion score to contribute additional evidence.
        #
        # Without Text + Image:
        #   retain the existing GAT/modality behaviour.
        # --------------------------------------------------------------

        if fusion_result is not None:

            fusion_score = float(
                fusion_result[
                    "harm_score"
                ]
            )

            final_score = max(
                fusion_score,
                fused_score,
            )

            # The threshold must correspond to whichever score actually
            # determines the final decision.
            if fusion_score >= fused_score:

                threshold = float(
                    fusion_result[
                        "threshold"
                    ]
                )

            else:

                threshold = float(
                    get_coefficient(
                        "final_harm_threshold"
                    )
                )

        else:

            final_score = max(
                graph_score,
                fused_score,
            )

            threshold = float(
                get_coefficient(
                    "final_harm_threshold"
                )
            )

        verdict = (
            "HARMFUL"
            if final_score >= threshold
            else "SAFE"
        )

        # --------------------------------------------------------------
        # Policy / evidence
        # --------------------------------------------------------------

        matched_pattern = score.get(
            "matched_pattern"
        )

        policy_clause = score.get(
            "policy_clause"
        )

        triggered_elements = score.get(
            "triggered_elements",
            [],
        )

        # For the fusion model, don't claim that the GAT's category
        # prediction is what produced the fusion result. Use explicit
        # encoder policy-category metadata instead.
        if fusion_result is not None:

            fusion_clause = (
                _policy_clause_from_elements(
                    elements
                )
            )

            if fusion_clause is not None:

                policy_clause = (
                    fusion_clause
                )

            triggered_elements = (
                _fusion_triggered_elements(
                    elements
                )
            )

        triggered_category = None

        if isinstance(
            policy_clause,
            dict,
        ):

            triggered_category = policy_clause.get(
                "clause_id"
            )

        # --------------------------------------------------------------
        # Explainability
        # --------------------------------------------------------------

        shap_scores: List[Any] = []

        explanation = ""

        if fusion_result is not None:

            # The SHAP/GNN explainers were built for the GAT and should
            # not be presented as explanations of the separate fusion
            # classifier.
            explanation = _fusion_explanation(
                fusion_result,
                policy_clause,
                triggered_elements,
            )

        else:

            try:

                shap_result = (
                    self.shap_explainer.explain(
                        graph
                    )
                    if self.shap_explainer
                    else {}
                )

                gnn_result = (
                    self.gnn_explainer.explain(
                        graph
                    )
                    if self.gnn_explainer
                    else {}
                )

                shap_scores = shap_result.get(
                    "node_scores",
                    shap_result.get(
                        "attributions",
                        [],
                    ),
                )

                report = (
                    self.report_generator.generate(
                        graph_dict=graph,
                        shap_result=shap_result,
                        gnn_result=gnn_result,
                        matched_pattern=matched_pattern,
                        policy_clause=policy_clause,
                    )
                )

                explanation = report.get(
                    "explanation",
                    "",
                )

            except Exception as exc:

                print(
                    "[CHEM][api] Explainability "
                    f"degraded: {exc}"
                )

                explanation = (
                    _fallback_explanation(
                        policy_clause,
                        triggered_elements,
                    )
                )

        # --------------------------------------------------------------
        # Response
        # --------------------------------------------------------------

        return {
            "harm_score": round(
                final_score,
                4,
            ),
            "verdict": verdict,
            "policy_clause": policy_clause,
            "triggered_category": triggered_category,
            "triggered_elements": triggered_elements,
            "nodes": graph.get(
                "nodes",
                [],
            ),
            "edges": graph.get(
                "edges",
                [],
            ),
            "explanation": explanation,
            "cross_modal_flag": cross_modal_flag,
            "shap_scores": shap_scores,
            "modality_scores": {
                k: round(
                    float(v),
                    4,
                )
                for k, v in modality_scores.items()
            },
            "fusion_model_used": fusion_used,
            "text_image_fusion": (
                fusion_result
                if fusion_result is not None
                else None
            ),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reindex(
    elements: List[Dict[str, Any]],
    modality: str,
    offset: int,
) -> List[Dict[str, Any]]:
    """
    Ensure element ids are globally unique across modalities.
    """

    out: List[
        Dict[str, Any]
    ] = []

    for i, element in enumerate(elements):

        element = dict(
            element
        )

        element.setdefault(
            "modality",
            modality,
        )

        element["id"] = (
            f"{modality}_{offset + i}"
        )

        out.append(element)

    return out


def _fallback_explanation(
    policy_clause: Any,
    triggered: List[Any],
) -> str:
    """
    Produce a minimal explanation if the GAT explainability stack fails.
    """

    if isinstance(
        policy_clause,
        dict,
    ):

        clause = policy_clause.get(
            "title",
            "an unmapped policy",
        )

    else:

        clause = (
            "an unmapped policy"
        )

    return (
        f"This content was flagged under "
        f"{clause}. "
        f"{len(triggered)} element(s) "
        "contributed to the decision. "
        "Detailed attribution was "
        "unavailable for this request."
    )


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title=(
        "CHEM — "
        "Compositional Harm Emergence Modeling"
    ),
    description=(
        "Policy-aware multimodal content "
        "moderation with explainable decisions."
    ),
    version=load_policy_config().get(
        "meta",
        {},
    ).get(
        "version",
        "1.0.0",
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_static_dir = os.path.join(
    os.path.dirname(
        os.path.dirname(
            __file__
        )
    ),
    "static",
)

if os.path.isdir(
    _static_dir
):

    app.mount(
        "/static",
        StaticFiles(
            directory=_static_dir
        ),
        name="static",
    )


pipeline = CHEMPipeline()


@app.get(
    "/",
    include_in_schema=False,
)
def root() -> FileResponse:

    return FileResponse(
        os.path.join(
            _static_dir,
            "index.html",
        )
    )


@app.on_event(
    "startup"
)
def _startup() -> None:
    """FastAPI startup hook."""

    pipeline.load()


@app.get(
    "/health"
)
def health() -> Dict[str, Any]:
    """
    Return model loading status.
    """

    return {
        "status": (
            "ok"
            if pipeline.loaded
            else "degraded"
        ),
        "models_loaded": pipeline.loaded,
        "error": pipeline.load_error,
    }


@app.post(
    "/analyze"
)
async def analyze_endpoint(
    text: Optional[str] = Form(
        default=None
    ),
    image: Optional[UploadFile] = File(
        default=None
    ),
    audio: Optional[UploadFile] = File(
        default=None
    ),
    video: Optional[UploadFile] = File(
        default=None
    ),
) -> JSONResponse:
    """
    Analyse multimodal content.

    Accepts any subset of:
        text
        image
        audio
        video
    """

    if not pipeline.loaded:

        return JSONResponse(
            status_code=503,
            content={
                "error": (
                    "Models not loaded: "
                    f"{pipeline.load_error}"
                )
            },
        )

    tmp_paths: List[str] = []

    try:

        image_bytes = (
            await image.read()
            if image is not None
            else None
        )

        # --------------------------------------------------------------
        # Audio temporary file
        # --------------------------------------------------------------

        audio_path = None

        if audio is not None:

            audio_path = _spool(
                await audio.read(),
                suffix=os.path.splitext(
                    audio.filename
                    or "a.wav"
                )[1],
            )

            tmp_paths.append(
                audio_path
            )

        # --------------------------------------------------------------
        # Video temporary file
        # --------------------------------------------------------------

        video_path = None

        if video is not None:

            video_path = _spool(
                await video.read(),
                suffix=os.path.splitext(
                    video.filename
                    or "v.mp4"
                )[1],
            )

            tmp_paths.append(
                video_path
            )

        # --------------------------------------------------------------
        # Main inference
        # --------------------------------------------------------------

        result = pipeline.analyze(
            text=text,
            image_bytes=image_bytes,
            audio_path=audio_path,
            video_path=video_path,
        )

        return JSONResponse(
            content=_sanitize(
                result
            )
        )

    except Exception as exc:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "error": (
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )
            },
        )

    finally:

        for path in tmp_paths:

            try:

                os.remove(path)

            except OSError:

                pass


def _sanitize(
    obj: Any,
) -> Any:
    """
    Recursively replace NaN/Infinity floats so
    the payload is JSON-safe.
    """

    import math

    if isinstance(
        obj,
        dict,
    ):

        return {
            key: _sanitize(value)
            for key, value in obj.items()
        }

    if isinstance(
        obj,
        list,
    ):

        return [
            _sanitize(value)
            for value in obj
        ]

    if isinstance(
        obj,
        float,
    ) and (
        math.isnan(obj)
        or math.isinf(obj)
    ):

        return None

    return obj


def _spool(
    data: bytes,
    suffix: str = "",
) -> str:
    """
    Write uploaded bytes to a temporary file.
    """

    fd, path = tempfile.mkstemp(
        suffix=suffix
    )

    with os.fdopen(
        fd,
        "wb",
    ) as handle:

        handle.write(data)

    return path


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )