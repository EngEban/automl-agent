"""Trusted request intent and execution plan for the Pipeline Agent."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.core.model_catalog import list_estimators


_FULL_RUN = re.compile(
    # English
    r"\b(run|start|execute|perform|complete)\b.{0,70}\b(full\s+pipeline|pipeline|analysis)\b"
    r"|\b(analyze|analyse)\b.{0,50}\b(dataset|data|file|table)\b"
    r"|\bautomate\b.{0,50}\bdataset\b"
    # Arabic
    r"|(?:شغل|شغّل|نفذ|نفّذ|دير|أجر|اعمل|اعملي)\s.{0,60}(?:البايبلاين|pipeline|التحليل|تحليل\s+كامل|كلها|كله|بالكامل)"
    r"|(?:حلل|حلّل|أحلل|تحليل)\s.{0,60}(?:البيانات|الداتا|الملف|الجدول|الداتاسيت|كامل|كلها|كله|بالكامل)"
    r"|تحليل\s+كامل"
    r"|بايبلاين\s+كامل",
    re.IGNORECASE,
)
_TRAIN = re.compile(
    # English
    r"\b(train|fit|build)\b.{0,60}\b(model|models|classifier|regressor|training)\b"
    r"|\b(train|fit|start|run|execute)\b.{0,40}\b(model\s+)?training\b"
    r"|\b(train|fit)\s+(a\s+)?(classification|regression)\b"
    # Arabic — verb + model, or verb + task type
    r"|(?:درب|دربت|درّب|تدريب|أدرب|سأدرب|نادرب|يدرب|تدرب|ندرب|تدرّب).{0,60}(?:موديل|نموذج|classifier|regressor|الموديل|النموذج)"
    r"|(?:ابن|ابنِ|أبني|ابني|بناء|بنيت|سأبني|نبني|يبني|تبني).{0,40}(?:موديل|نموذج|classifier|regressor|الموديل|النموذج)"
    r"|(?:درب|درّب|تدريب)\s+(?:classification|regression|تصنيف|انحدار)",
    re.IGNORECASE,
)
_FEATURE_SELECTION_RECOMMENDATION = re.compile(
    r"\b(recommend(?:ation)?|suggest|advise|propose)\b.{0,70}\bfeature\s+selection\b"
    r"|\bfeature\s+selection\b.{0,70}\b(recommend|suggest|advise|propose)\b"
    r"|\b(?:melyron|automatic|auto)\s+feature\s+selection\b"
    r"|(?:اقترح|رشح|رشّح|توصية).{0,50}(?:اختيار\s+(?:الميزات|الخصائص)|feature\s+selection)"
    r"|(?:اختيار\s+(?:الميزات|الخصائص)).{0,50}(?:توصية|اقترح|رشح)",
    re.IGNORECASE,
)
_CLUSTERING_REQUEST = re.compile(
    r"\b(?:run|perform|apply|start|execute|cluster|group|find|discover)\b.{0,60}\b(?:clustering|clusters?|groups?)\b"
    r"|\b(?:cluster|group)\b.{0,45}\b(?:customers|users|products|records|rows|data|dataset)\b"
    r"|(?:عنقد|عنقدة|تجميع|جمّع|جمع)\s.{0,60}(?:البيانات|الداتا|الصفوف|السجلات|العملاء|المستخدمين|المنتجات|مجموعات)"
    r"|(?:شغل|شغّل|نفذ|نفّذ|اعمل|أجر|طبق|طبّق)\s.{0,50}(?:التجميع|العنقدة|clustering|clusters?)",
    re.IGNORECASE,
)
_ANOMALY_REQUEST = re.compile(
    r"\b(?:detect|find|identify|flag|score|run|perform|apply|start|execute)\b.{0,60}\b(?:anomal(?:y|ies|ous)|outliers?)\b"
    r"|\b(?:anomaly|outlier)\s+detection\b.{0,35}\b(?:dataset|data|records|rows)\b"
    r"|(?:اكتشف|اكتشاف|كشف|اكشف|حدد|حدّد|نفذ|نفّذ|شغل|شغّل|طبق|طبّق).{0,60}(?:الشذوذ|القيم\s+الشاذة|الحالات\s+الشاذة|outliers?|anomal(?:y|ies))",
    re.IGNORECASE,
)
_DR_TERMS = re.compile(
    r"\b(?:dimensionality\s+reduction|dimension\s+reduction|reduce\s+(?:the\s+)?dimensions|"
    + "|".join(re.escape(name) for name in sorted({
        name for spec in list_estimators("dimensionality_reduction")
        for name in (spec.display_name, spec.legacy_name, spec.id.split(".")[-1].replace("_", " "))
    }, key=len, reverse=True))
    + r")\b|(?:تقليل\s+الأبعاد|خفض\s+الأبعاد|قلل\s+الأبعاد|خفّض\s+الأبعاد|خفض\s+الأبعاد)", re.IGNORECASE,
)
_DR_ACTION = re.compile(
    r"(?:\b(?:run|perform|apply|start|execute|fit|use|transform)\s+(?:(?:the|a|an)\s+)?|"
    r"(?:نفذ|نفّذ|شغل|شغّل|طبق|طبّق|قلل|خفّض)\s*)$",
    re.IGNORECASE,
)


def _explicit_dr_execution(text: str) -> bool:
    for term in _DR_TERMS.finditer(text):
        if term.group().casefold().startswith("reduce "):
            return True
        if term.group().startswith(("قلل", "خفّض", "خفض")):
            return True
        if _DR_ACTION.search(text[:term.start()]):
            if not re.match(r"\s+(?:results?|outputs?|coordinates|components)\b", text[term.end():], re.IGNORECASE):
                return True
    return False
_EXPLANATION = re.compile(
    # English — anchored to start
    r"^\s*(what|why|how|explain|describe|tell me|can you explain|could you explain|"
    r"what does|how does|should i)\b"
    # Arabic — question words anywhere (needs boundary)
    r"|(?:^|[\s،؛؟.,!?])(?:ايش|إيش|وش|شنو|شو|كيف|كيفاش|ليش|لماذا|اشرح|اشرحلي|اشرحي|فسر|وضح|وضحلي|وضحي)(?:[\s،؛؟.,!?]|$)"
    r"|(?:^|[\s،؛؟.,!?])(?:ما\s+هو|ما\s+هي|ما\s+معنى|شو\s+هو|شو\s+هي|شو\s+معنى)(?:[\s،؛؟.,!?]|$)",
    re.IGNORECASE,
)
_TARGET_CHANGE = re.compile(
    # English
    r"^\s*(set|change|select|choose|switch|use)\b.{0,45}\b(target|label|outcome)\b"
    r"|\bchange\b.{0,30}\b(target|label|outcome)\b"
    # Arabic — verb + target
    r"|(?:غير|غيّر|خلي|خلّي|اختار|اختر|بدل|بدّل|حدد|اجعل)\s+.{0,40}(?:الهدف|التارجت|target|label|outcome)"
    r"|(?:غير|غيّر|بدل|بدّل)\s+(?:الهدف|التارجت)",
    re.IGNORECASE,
)
_TARGET_VALUE_PATTERNS = (
    # English: "target is X", "use X as target"
    re.compile(
        r"\b(?:target|label|outcome)(?:\s+column)?\s*(?:is|=|to|as|:)\s*"
        r"[\"']?([A-Za-z_][A-Za-z0-9 .-]{0,99})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:use|choose|select)\s+[\"']?([A-Za-z_][A-Za-z0-9 .-]{0,99})"
        r"[\"']?\s+as\s+(?:the\s+)?(?:target|label|outcome)\b",
        re.IGNORECASE,
    ),
    # Arabic: "الهدف هو X" / "الهدف: X"
    re.compile(
        r"(?:الهدف|التارجت|target|label|outcome)\s*(?:هو|هي|يكون|=|:)\s*"
        r"[\"']?([\u0600-\u06FFA-Za-z_][\u0600-\u06FFA-Za-z0-9 _.-]{0,99})",
        re.IGNORECASE,
    ),
    # Arabic: "استخدم X كهدف" / "خذ X كـ target"
    re.compile(
        r"(?:استخدم|اختر|اختار|خذ|خد|اعتبرها|اعتبر)\s+"
        r"[\"']?([\u0600-\u06FFA-Za-z_][\u0600-\u06FFA-Za-z0-9 _.-]{0,99})"
        r"[\"']?\s+(?:كهدف|كتارجت|كـ\s*target|كـ\s*label)",
        re.IGNORECASE,
    ),
)


def _explicit_task_type(text: str) -> str | None:
    """Read an unambiguous task choice from a guided Simple Mode prompt."""
    classification = bool(re.search(r"\bclassification\b", text, re.IGNORECASE))
    regression = bool(re.search(r"\bregression\b", text, re.IGNORECASE))
    if classification == regression:
        return None
    return "classification" if classification else "regression"


_PLAN = re.compile(
    r"\b(plan|planning|recommend a workflow|prepare a workflow)\b"
    r"|(?:خطة|خطط|خطط|اقترح\s+خطة|اعدد|حضر\s+خطة|رتب\s+خطة)",
    re.IGNORECASE,
)
_PROFILE = re.compile(
    r"\b(profile|profiling|eda|explore|exploratory|inspect|summari[sz]e)\b"
    r"|(?:استكشف|استكشاف|eda|profile|احصائيات|احصاء|تحليل\s+استكشافي|اعرض\s+وصف)",
    re.IGNORECASE,
)
_REPORT = re.compile(
    r"\b(report|pdf|notebook)\b"
    r"|(?:تقرير|ريبورت|notebook|دفتر|ملف\s+pdf)",
    re.IGNORECASE,
)
_KAGGLE = re.compile(
    r"\b(download|load|import|use)\b.{0,50}\bkaggle\b"
    r"|(?:نزل|نزّل|حمل|حمّل|جيب|جلب|استورد|استيراد|سحب)\s+.{0,50}(?:kaggle|كاجل|كاجل|كجل)",
    re.IGNORECASE,
)
_PREDICTION = re.compile(
    r"\b(predict|prediction|score this row|classify these records)\b"
    r"|(?:توقع|توقّع|توقعات|تنبأ|تنبؤ|predict|prediction)",
    re.IGNORECASE,
)
_COMPARE_RESULTS = re.compile(
    r"\b(compare|show|summari[sz]e)\b.{0,50}\b(model\s+)?(results|metrics|scores)\b"
    r"|(?:قارن|مقارنة|اعرض|أظهر|شوف)\s+.{0,50}(?:النتائج|نتائج|المقاييس|metrics|scores)",
    re.IGNORECASE,
)
# --- Read-only dataset lifecycle / image guidance intents -------------
# These tools never mutate, train, export, cancel, or retry anything;
# wiring them here only makes the documented read-only tools reachable
# from chat.  Versions/imports are shared by tabular and image data.
_DATASET_VERSIONS = re.compile(
    r"\b(?:dataset\s+versions?|version\s+(?:history|lineage)|"
    r"versions?\s+of\s+(?:the\s+|this\s+)?dataset|dataset\s+(?:snapshots?|lineage))\b"
    r"|(?:إصدارات|اصدارات|نسخ)\s+(?:البيانات|الداتا|الداتاسيت|المجموعة)"
    r"|(?:سجل|تاريخ|تسلسل)\s+(?:الإصدارات|الاصدارات|النسخ)"
    r"|(?:اللقطات|لقطات)\s+(?:البيانات|الداتا|الداتاسيت)",
    re.IGNORECASE,
)
_IMPORT_STATUS = re.compile(
    r"\b(?:import\s+(?:jobs?|status|progress)|"
    r"(?:status|progress)\s+of\s+(?:the\s+|my\s+)?(?:dataset\s+)?imports?|"
    r"asynchronous\s+imports?|async\s+imports?)\b"
    r"|(?:حالة|تقدم|تقدّم|مهام|وظائف)\s+(?:الاستيراد|استيراد\s+(?:البيانات|الداتا))"
    r"|استيراد\s+(?:غير\s+متزامن|بالخلفية|في\s+الخلفية)",
    re.IGNORECASE,
)
_IMAGE_ERRORS = re.compile(
    r"\b(?:(?:analy[sz]e|inspect|show|explain|review)\b.{0,50}\b"
    r"(?:image\s+)?(?:errors?|mistakes?|misclassif\w*|false\s+(?:positives?|negatives?))"
    r"|(?:image\s+)?error\s+analysis|misclassified\s+images?|"
    r"per[- ]class\s+(?:errors?|false\s+(?:positives?|negatives?)))\b"
    r"|(?:حلل|حلّل|تحليل|افحص|اعرض|اشرح)\s+.{0,40}"
    r"(?:أخطاء|اخطاء|الأخطاء|الصور\s+الخاطئة|سوء\s+التصنيف)"
    r"|(?:أخطاء|اخطاء)\s+(?:الصور|التصنيف|النموذج|الموديل)",
    re.IGNORECASE,
)
_IMAGE_RESUME = re.compile(
    r"\b(?:(?:can|could|how\s+do)\s+i\s+resume|resume\s+(?:the\s+)?"
    r"(?:interrupted\s+|failed\s+|cancelled\s+)?(?:image\s+)?(?:training|run)|"
    r"resum(?:e|able|ing)\b.{0,40}\b(?:training|run|checkpoint)|"
    r"continue\s+(?:the\s+)?interrupted\s+(?:training|run))\b"
    r"|(?:استئناف|استكمال|أستأنف|استأنف|اكمل|أكمل)\s+.{0,40}"
    r"(?:التدريب|تدريب|التشغيل|النموذج|الموديل)"
    r"|(?:هل\s+)?(?:يمكن|أقدر|اقدر)\s+(?:استئناف|استكمال)",
    re.IGNORECASE,
)
_IMAGE_EXPORT_READINESS = re.compile(
    r"\b(?:onnx\b.{0,40}\b(?:readiness|ready|export)|"
    r"(?:export|deployment|deploy)\s+readiness|"
    r"ready\s+to\s+(?:export|deploy)|can\s+i\s+export\b.{0,40}\bonnx)\b"
    r"|(?:جاهزية|جاهز)\s+.{0,40}(?:التصدير|تصدير|النشر|onnx)"
    r"|(?:تصدير|نشر)\s+(?:النموذج|الموديل)\s+.{0,20}(?:onnx|جاهز)",
    re.IGNORECASE,
)

# --- Explicit denial / quotation guard -------------------------------------
# Costly tools are authorized by trusted backend intent detection, never by
# hoping the LLM obeys a prompt. A denial that governs an action removes that
# action before precedence is applied. Quoted commands are discussion, not
# authorization, unless an unquoted command also appears.
_NEGATION = (
    r"(?:do\s+not|don't|dont|never|avoid|stop|refrain\s+from|without|"
    r"لا\s+تقم\s+ب|لا\s+أريد|لا\s+اريد|لا|ما\s+بدي|بديش|مش\s+عايز|مش\s+حابب|مش|مو|من\s+دون|بدون|ممنوع)"
)
_ACTION_STEMS = {
    "train": r"(?:train|fit|build|training|درب|درّب|تدريب|ابن|ابنِ|بناء)",
    "full_run": r"(?:run|start|execute|perform|analyze|analyse|شغل|شغّل|نفذ|نفّذ|حلل|حلّل|تحليل)",
    "clustering": r"(?:cluster|clustering|group|عنقد|عنقدة|تجميع|جمّع|جمع)",
    "anomaly": r"(?:detect|find|identify|flag|score|anomaly|anomalies|outliers?|اكتشف|اكتشاف|كشف|الشذوذ)",
    "dr": r"(?:dimensionality\s+reduction|dimension\s+reduction|reduce\s+(?:the\s+)?dimensions|تقليل\s+الأبعاد|خفض\s+الأبعاد)",
    "kaggle": r"(?:download|load|import|kaggle|نزل|نزّل|حمل|حمّل|استورد|كاجل)",
    "report": r"(?:report|pdf|notebook|تقرير|ريبورت)",
    "profile": r"(?:profile|eda|explore|inspect|استكشف|استكشاف)",
    "plan": r"(?:plan|planning|خطة|خطط)",
    "feature_selection": r"(?:feature\s+selection|اختيار\s+(?:ال)?(?:ميزات|خصائص))",
    "dataset_versions": r"(?:dataset\s+versions?|version\s+history|إصدارات\s+البيانات|سجل\s+الإصدارات)",
    "import_status": r"(?:import\s+(?:jobs?|status|progress)|حالة\s+الاستيراد|مهام\s+الاستيراد)",
    "image_errors": r"(?:error\s+analysis|image\s+errors?|تحليل\s+الأخطاء|أخطاء\s+الصور)",
    "image_resume": r"(?:resume|resumable|استئناف|استكمال\s+التدريب)",
    "image_export": r"(?:onnx|export\s+readiness|جاهزية\s+التصدير|تصدير\s+النموذج)",
}
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'|«[^»]*»|“[^”]*”")


def _without_quoted(text: str) -> str:
    return _QUOTED.sub(" ", text)


def _denied_categories(text: str) -> frozenset[str]:
    denied: set[str] = set()
    for category, stem in _ACTION_STEMS.items():
        # Negation governing the action: "do not train", "لا تدرب نموذج",
        # "never run clustering". The bounded window avoids treating
        # "analyze without a target" as a denial of analysis.
        pattern = re.compile(
            _NEGATION + r"(?:\s+[^\s;.,،؛!?؟]+){0,5}?\s*(?:" + stem + r")",
            re.IGNORECASE,
        )
        if pattern.search(text):
            denied.add(category)
    return frozenset(denied)


_FEATURE_SELECTION_OPT_OUT = re.compile(
    r"(?:without|no|disable|turn\s+off|skip|omit|exclude|do\s+not\s+(?:use|apply|run)|don't\s+(?:use|apply|run))"
    r"(?:\s+[^\s;.,،؛!?؟]+){0,2}?\s*(?:feature\s+selection)"
    r"|(?:بدون|من\s+دون|من\s+غير|لا\s+(?:تستخدم|تطبق|تطبّق|تشغل|تشغّل)|عطّل|عطل|أوقف|اوقف|تخطَّ|تخطى|استبعد)"
    r"(?:\s+[^\s;.,،؛!?؟]+){0,3}?\s*(?:اختيار\s+(?:ال|لل)?(?:ميزات|خصائص)|feature\s+selection)",
    re.IGNORECASE,
)


def feature_selection_opt_out_requested(text: str) -> bool:
    """True when the user explicitly refuses feature selection.

    Covers English ("train without feature selection", "disable feature
    selection") and Arabic ("درّب بدون اختيار ميزات", "لا تستخدم اختيار
    الخصائص"). Quoted text is discussion, not an instruction, matching the
    denial guard above.
    """
    return bool(_FEATURE_SELECTION_OPT_OUT.search(_without_quoted(text)))


BASE_TOOLS = frozenset({"get_session_status", "inspect_dataset", "get_operations_log"})
TRAIN_TOOLS = frozenset({"train_models"})
FULL_PIPELINE_TOOLS = frozenset({"rerun_pipeline"})

# --- Image classification intents (Phase 10, unified Agent) -----------
_IMAGE_TERMS = re.compile(
    r"\b(?:image|images|photo|photos|picture|pictures|cnn|resnet|mobilenet|"
    r"efficientnet)\b|(?:صور|صورة|تصنيف\s+الصور|الصور)",
    re.IGNORECASE,
)
_IMAGE_TRAIN = re.compile(
    r"\b(?:train|fit|build|start|run)\b.{0,60}\b(?:image|images|cnn|resnet|"
    r"mobilenet|efficientnet|classifier|model|training)\b"
    r"|\bclassify\b.{0,40}\b(?:image|images|photos?|pictures?)\b"
    r"|(?:درب|درّب|تدريب|ابن|ابني|بناء|شغل|شغّل|نفذ|نفّذ).{0,60}"
    r"(?:صور|الصور|نموذج|موديل|تصنيف)"
    r"|(?:صنف|صنّف|تصنيف)\s+(?:ال)?صور",
    re.IGNORECASE,
)
_IMAGE_RECOMMEND = re.compile(
    r"\b(?:recommend|suggest|which|what|best|choose|architecture|config|"
    r"configuration|hyperparameters?)\b.{0,60}\b(?:architecture|model|config|"
    r"configuration|resnet|mobilenet|efficientnet|epochs?|settings?)\b"
    r"|(?:اقترح|رشح|رشّح|توصية|أي|اي|أفضل|افضل|اختار|اختر).{0,50}"
    r"(?:معمارية|نموذج|موديل|إعدادات|اعدادات|architecture|config)"
    r"|(?:معمارية|إعدادات|اعدادات)\s+(?:التدريب|النموذج|مناسبة)",
    re.IGNORECASE,
)
_IMAGE_STATUS = re.compile(
    r"\b(?:status|progress|monitor|how\s+is|finished|done|running)\b.{0,50}"
    r"\b(?:training|run|epoch|model)\b"
    r"|\b(?:training|run)\s+(?:status|progress)\b"
    r"|(?:حالة|تقدم|تقدّم|راقب|مراقبة|خلص|انتهى|اكتمل).{0,40}"
    r"(?:التدريب|تدريب|التشغيل|النموذج|الموديل)",
    re.IGNORECASE,
)
_IMAGE_RESULTS = re.compile(
    r"\b(?:explain|interpret|results?|metrics?|accuracy|confusion|"
    r"per[- ]class|evaluation|performance)\b"
    r"|(?:اشرح|فسر|وضح|نتائج|النتائج|دقة|الدقة|مقاييس|تقييم|"
    r"مصفوفة\s+(?:الارتباك|الخلط)|أداء|اداء)",
    re.IGNORECASE,
)
_IMAGE_MODELS = re.compile(
    r"\b(?:registered|registry|saved|available|list|show)\b.{0,40}\bmodels?\b"
    r"|\bmodels?\b.{0,30}\b(?:registry|registered|versions?)\b"
    r"|(?:النماذج|الموديلات|نماذج)\s+(?:المسجلة|المتاحة|المحفوظة)"
    r"|(?:سجل|ريجستري|registry)\s+(?:النماذج|الموديلات)",
    re.IGNORECASE,
)
_IMAGE_NOTEBOOK = re.compile(
    r"\b(?:notebook|colab|kaggle)\b|(?:دفتر|نوت\s*بوك|كولاب|كاجل)",
    re.IGNORECASE,
)
_IMAGE_INSPECT = re.compile(
    r"\b(?:inspect|profile|explore|distribution|classes|quality|imbalance|"
    r"duplicates?|check|examine|summary|summari[sz]e)\b"
    r"|(?:افحص|فحص|استكشف|توزيع|الفئات|الكلاسات|classes|جودة|الجودة|"
    r"عدم\s+توازن|تكرار|مكرر|ملخص|وصف)\s*(?:الصور|الداتا|البيانات|الفئات|الكلاسات)?",
    re.IGNORECASE,
)
IMAGE_READ_TOOLS = frozenset({
    "get_session_status", "inspect_image_dataset",
    "get_image_training_status", "explain_image_results", "list_image_models",
    "profile_image_dataset", "compare_image_runs",
    "inspect_dataset_versions", "get_dataset_import_status",
    "analyze_image_errors", "image_resume_guidance",
    "image_export_readiness",
})
# Shared by tabular and image sessions (not image-only tools).
SHARED_READ_TOOLS = frozenset({
    "inspect_dataset_versions", "get_dataset_import_status",
})
_IMAGE_BENCHMARK = re.compile(
    r"\b(?:benchmark|automl|compare\s+(?:models?|runs?|candidates?)|"
    r"hyperparameter|tuning|best\s+(?:model|architecture))\b"
    r"|(?:مقارنة\s+(?:النماذج|الموديلات|التشغيلات)|بنچمارك|بينشمارك|"
    r"أفضل\s+(?:نموذج|موديل|معمارية)|بحث\s+عن\s+الإعدادات|ضبط\s+الإعدادات)",
    re.IGNORECASE,
)
_IMAGE_PROFILE = re.compile(
    r"\b(?:profile|quality\s+score|near[- ]duplicates?|blurry|representation|"
    r"clustering|anomal(?:y|ies))\b"
    r"|(?:جودة\s+الصور|ملف\s+الجودة|صور\s+مكررة|تمثيل\s+بصري|"
    r"تجميع\s+الصور|شذوذ\s+الصور)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RequestPlan:
    """A small in-memory plan; persisted AnalysisPlan stays the approval record."""

    intent: str
    mode: str
    session_id: str
    target_column: str | None
    task_type: str | None
    allowed_tools: frozenset[str]
    execution_order: tuple[str, ...]
    missing_information: tuple[str, ...]
    requires_expensive_execution: bool
    approved_dimensionality_reduction: dict[str, Any] | None = None
    approved_composition: dict[str, Any] | None = None
    feature_selection_opt_out: bool = False
    modality: str = "tabular"
    approved_image_training: bool = False

    def to_prompt_dict(self) -> dict[str, Any]:
        result = {
            "intent": self.intent,
            "mode": self.mode,
            "modality": self.modality,
            "selected_session": self.session_id,
            "target_column": self.target_column,
            "task_type": self.task_type or "automatic Task 07 inference at training time",
            "allowed_tools": sorted(self.allowed_tools),
            "execution_order": list(self.execution_order),
            "missing_information": list(self.missing_information),
            "requires_expensive_execution": self.requires_expensive_execution,
        }
        if self.approved_dimensionality_reduction is not None:
            result["approved_dimensionality_reduction"] = self.approved_dimensionality_reduction
        if self.approved_composition is not None:
            result["approved_composition"] = self.approved_composition
        if self.feature_selection_opt_out:
            result["feature_selection_opt_out"] = True
        return result


def _read_only_guidance_intent(
    intent_text: str, denied: frozenset[str], *, modality: str
) -> tuple[str, str] | None:
    """Map lifecycle/guidance questions to their single read-only tool.

    Checked before training/import execution intents so e.g. "status of
    my Kaggle import job" or "can I resume training?" can never be read
    as a command to import or train.  Explicit denial wins.
    """
    candidates = [
        ("dataset_versions", _DATASET_VERSIONS, "inspect_dataset_versions"),
        ("import_status", _IMPORT_STATUS, "get_dataset_import_status"),
    ]
    if modality == "image":
        candidates += [
            ("image_errors", _IMAGE_ERRORS, "analyze_image_errors"),
            ("image_resume", _IMAGE_RESUME, "image_resume_guidance"),
            ("image_export", _IMAGE_EXPORT_READINESS, "image_export_readiness"),
        ]
    for category, pattern, tool in candidates:
        if category not in denied and pattern.search(intent_text):
            return category, tool
    return None


def _image_request_plan(
    *,
    session_id: str,
    mode: str,
    intent_text: str,
    denied: frozenset[str],
    asks_for_explanation: bool,
    explicit_report: bool,
    approved_image_training: bool,
) -> RequestPlan:
    """Trusted intent for image sessions in the same unified Agent.

    Costly training is never directly authorized by a chat message: an
    explicit train request only enables proposing a plan, and
    ``start_image_training`` is enabled solely for the approved-plan
    execution turn (the executor re-checks the durable approval).
    External upload, registration, and deletion have no tools at all.
    """
    def plan(intent, allowed, order, expensive=False, missing=()):
        return RequestPlan(
            intent=intent,
            mode=mode,
            session_id=session_id,
            target_column=None,
            task_type="image_classification",
            allowed_tools=frozenset(allowed),
            execution_order=tuple(order),
            missing_information=tuple(missing),
            requires_expensive_execution=expensive,
            modality="image",
            approved_image_training=approved_image_training,
        )

    if approved_image_training and "train" not in denied:
        return plan(
            "start_image_training",
            {"inspect_image_dataset", "start_image_training"},
            ("inspect_image_dataset", "start_image_training"),
            expensive=True,
        )
    guidance = _read_only_guidance_intent(intent_text, denied, modality="image")
    if guidance is not None:
        intent, tool = guidance
        missing = ()
        if tool in {"image_resume_guidance", "image_export_readiness"}:
            # Guidance only: resuming/exporting stays an explicit user
            # action outside chat, exactly as before this wiring.
            missing = (
                "explicit user action outside chat before resuming "
                "training or exporting the model",
            )
        return plan(intent, {tool}, (tool,), missing=missing)
    # "Recommend an architecture for image classification" mentions the
    # task, not a command to train; an explicit train verb still wins.
    recommend_requested = bool(_IMAGE_RECOMMEND.search(intent_text)) and not re.search(
        r"\b(?:train|fit|start|run)\b|(?:درب|درّب|شغل|شغّل|نفذ|نفّذ)",
        intent_text, re.IGNORECASE,
    )
    train_requested = (
        not asks_for_explanation
        and not recommend_requested
        and "train" not in denied
        and bool(_IMAGE_TRAIN.search(intent_text) or _TRAIN.search(intent_text))
    )
    report_requested = (
        explicit_report
        and bool(re.search(r"\b(?:report|pdf)\b|(?:تقرير|ريبورت)",
                           intent_text, re.IGNORECASE))
        and "report" not in denied
    )
    if train_requested and report_requested:
        # Multi-intent: plan both, declared — never silently drop the
        # report (CR3-21).  Training still needs plan approval first.
        return plan(
            "propose_image_training_and_report",
            {"inspect_image_dataset", "recommend_image_config",
             "propose_image_training_plan", "generate_report",
             "get_session_status"},
            ("inspect_image_dataset", "propose_image_training_plan",
             "generate_report"),
            missing=(
                "explicit user approval of the proposed image training "
                "plan before training starts; the report is generated "
                "after training completes",
            ),
        )
    if train_requested:
        return plan(
            "propose_image_training",
            {"inspect_image_dataset", "recommend_image_config",
             "propose_image_training_plan"},
            ("inspect_image_dataset", "propose_image_training_plan"),
            missing=(
                "explicit user approval of the proposed image training "
                "plan before training starts",
            ),
        )
    if _IMAGE_BENCHMARK.search(intent_text):
        return plan(
            "recommend_image_automl",
            {"inspect_image_dataset", "recommend_image_automl", "compare_image_runs"},
            ("inspect_image_dataset", "recommend_image_automl"),
            missing=(
                "explicit user confirmation before benchmark training starts",
            ),
        )
    if _IMAGE_PROFILE.search(intent_text):
        return plan(
            "profile_image_dataset",
            {"profile_image_dataset"},
            ("profile_image_dataset",),
        )
    if (
        _IMAGE_NOTEBOOK.search(intent_text)
        and "report" not in denied
        and re.search(
            r"\b(?:generate|create|export|open|download|make|get)\b"
            r"|(?:اعمل|أنشئ|انشئ|صدّر|صدر|افتح|نزّل|نزل|جهز|جهّز|ولّد|ولد|أنشئ|إنشاء|توليد)",
            intent_text, re.IGNORECASE)
    ):
        return plan(
            "generate_image_notebook",
            {"get_image_training_status", "generate_image_notebook"},
            ("generate_image_notebook",),
        )
    if explicit_report and re.search(
        r"\b(?:report|pdf)\b|(?:تقرير|ريبورت)", intent_text, re.IGNORECASE
    ) and "report" not in denied:
        return plan(
            "generate_image_report",
            {"get_session_status", "generate_report"},
            ("get_session_status", "generate_report"),
            expensive=True,
        )
    if _PREDICTION.search(intent_text):
        return plan(
            "image_prediction_help",
            {"list_image_models", "image_prediction_help"},
            ("image_prediction_help",),
        )
    if _IMAGE_MODELS.search(intent_text):
        return plan(
            "list_image_models",
            {"list_image_models"},
            ("list_image_models",),
        )
    if _IMAGE_STATUS.search(intent_text):
        return plan(
            "image_training_status",
            {"get_image_training_status"},
            ("get_image_training_status",),
        )
    if _IMAGE_RECOMMEND.search(intent_text) or (
        _PLAN.search(intent_text) and "plan" not in denied
    ):
        return plan(
            "recommend_image_config",
            {"inspect_image_dataset", "recommend_image_config",
             "propose_image_training_plan"},
            ("inspect_image_dataset", "recommend_image_config"),
            missing=(
                "explicit user approval before any training starts",
            ),
        )
    if _IMAGE_RESULTS.search(intent_text):
        return plan(
            "explain_image_results",
            {"explain_image_results", "get_image_training_status"},
            ("explain_image_results",),
        )
    if _IMAGE_INSPECT.search(intent_text) or _PROFILE.search(intent_text):
        return plan(
            "inspect_image_dataset",
            {"inspect_image_dataset"},
            ("inspect_image_dataset",),
        )
    if asks_for_explanation and (
        "train" in denied
        or not re.search(
            r"\b(?:train|fit|start|run|generate|create|export)\b"
            r"|(?:درب|درّب|شغل|شغّل|نفذ|نفّذ|اعمل|أنشئ|انشئ|صدّر|صدر)",
            intent_text, re.IGNORECASE,
        )
    ):
        # Pure explanation (e.g. "what is gradcam?", "explain what a
        # notebook is"): answer with at most the results/status read
        # tools, never the full read set or execution (CR3-21).
        if re.search(r"grad[- ]?cam|heatmap|explainab|تفسير|خرائط\s+الحرارة",
                     intent_text, re.IGNORECASE):
            return plan(
                "explain_image_results",
                {"explain_image_results"},
                ("explain_image_results",),
            )
        return plan(
            "answer_image_question",
            {"inspect_image_dataset", "get_image_training_status"},
            ("inspect_image_dataset",),
        )
    return plan(
        "answer_or_retrieve_image",
        {"inspect_image_dataset", "get_image_training_status",
         "explain_image_results", "list_image_models"},
        ("inspect_image_dataset",),
    )


def prepare_request_plan(
    *,
    session_id: str,
    user_message: str,
    mode: str = "simple",
    analysis_options: dict[str, Any] | None = None,
    current_target: str | None = None,
    approved_dimensionality_reduction: dict[str, Any] | None = None,
    approved_composition: dict[str, Any] | None = None,
    modality: str = "tabular",
    approved_image_training: bool = False,
) -> RequestPlan:
    """Restrict model tool access using the user's actual request and trusted options."""
    text = user_message.strip()
    intent_text = _without_quoted(text)
    denied = _denied_categories(intent_text)
    options = analysis_options or {}
    _explanation_match = _EXPLANATION.search(intent_text)
    asks_for_explanation = bool(_explanation_match)
    if asks_for_explanation:
        # "Run clustering then explain the results" is a command followed
        # by an explanation request, not a pure question: an explicit
        # command that starts before the explanation word still executes.
        _command_starts = [
            match.start()
            for pattern in (_CLUSTERING_REQUEST, _ANOMALY_REQUEST, _TRAIN, _FULL_RUN)
            for match in [pattern.search(intent_text)]
            if match
        ]
        if _command_starts and min(_command_starts) < _explanation_match.start():
            asks_for_explanation = False
    explicit_target_change = bool(_TARGET_CHANGE.search(intent_text))
    # A pure explanation question ("explain what a notebook is") must
    # not enable execution tools merely for mentioning the noun
    # (CR3-21); explicit commands were already un-flagged above.
    explicit_profile = not asks_for_explanation and bool(_PROFILE.search(intent_text))
    explicit_report = not asks_for_explanation and bool(_REPORT.search(intent_text))
    explicit_kaggle = not asks_for_explanation and bool(_KAGGLE.search(intent_text))
    explicit_plan = not asks_for_explanation and bool(_PLAN.search(intent_text))
    explicit_clustering = not asks_for_explanation and bool(_CLUSTERING_REQUEST.search(intent_text))
    explicit_anomaly = not asks_for_explanation and bool(_ANOMALY_REQUEST.search(intent_text))
    explicit_dr = not asks_for_explanation and any(
        not re.match(r"\s+(?:results?|outputs?|coordinates|components)\b", intent_text[term.end():], re.IGNORECASE)
        for term in _DR_TERMS.finditer(intent_text)
    )
    explicit_target = None
    for pattern in _TARGET_VALUE_PATTERNS:
        match = pattern.search(intent_text)
        if match:
            explicit_target = match.group(1).strip().strip(" .,:;'\"")
            break
    if not explicit_target and re.search(
            r"\b(?:target|label|outcome)\b|الهدف|التارجت", intent_text,
            re.IGNORECASE):
        # Keyword is outside quotes but the value itself may be quoted
        # ('target column is "churn"'): read the value from the
        # original text (CR3-21 without losing quoted values).
        for pattern in _TARGET_VALUE_PATTERNS:
            match = pattern.search(text)
            if match:
                explicit_target = match.group(1).strip().strip(" .,:;'\"")
                break
    if explicit_target:
        for separator in (
            " for training", " for the model", " so the model", " before training",
            r"\s+and\s+", r"\s+then\s+",
            r"\s+و(?:درب|درّب|شغل|شغّل|حلل|حلّل|نفذ|نفّذ|اعمل|ابن)\b",
        ):
            explicit_target = re.split(separator, explicit_target, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    explicit_target = options.get("target_column") or explicit_target

    run_requested = not asks_for_explanation and bool(_FULL_RUN.search(intent_text))
    train_requested = not asks_for_explanation and bool(_TRAIN.search(intent_text))
    explicit_feature_selection_recommendation = (
        mode == "advanced"
        and not asks_for_explanation
        # An already-approved recommendation in trusted options means
        # "train with it", not "create another proposal".
        and not options.get("feature_selection_recommendation_id")
        and bool(_FEATURE_SELECTION_RECOMMENDATION.search(intent_text))
    )
    cluster_term = re.search(r"\b(?:clustering|cluster(?:ing)?|k[- ]?means|dbscan|agglomerative)\b|(?:العنقدة|التجميع|تجميع|عنقدة)", intent_text, re.IGNORECASE)
    dr_term = _DR_TERMS.search(intent_text)
    explicit_composition = bool(
        not asks_for_explanation and dr_term and cluster_term and dr_term.end() <= cluster_term.start()
        and re.search(r"\b(?:then|followed by|afterwards|and then|before)\b|(?:ثم|و?بعدها|ومن ثم|وبعدين)",
                      intent_text[dr_term.end():cluster_term.start()], re.IGNORECASE)
        and (_explicit_dr_execution(intent_text) or explicit_plan)
    )
    # Explicit denial wins over every costly/expensive intent, including a
    # previously approved execution the user now tells us not to run.
    if "train" in denied:
        train_requested = False
    if "full_run" in denied:
        run_requested = False
    if "clustering" in denied:
        explicit_clustering = False
        explicit_composition = False
        approved_composition = None
    if "anomaly" in denied:
        explicit_anomaly = False
    if "dr" in denied:
        explicit_dr = False
        explicit_composition = False
        approved_dimensionality_reduction = None
        approved_composition = None
    if "kaggle" in denied:
        explicit_kaggle = False
    if "report" in denied:
        explicit_report = False
    if "profile" in denied:
        explicit_profile = False
    if "plan" in denied:
        explicit_plan = False
    if "feature_selection" in denied:
        explicit_feature_selection_recommendation = False
    # A user refusal of feature selection is an opt-out of the Simple Auto
    # policy (and of any recommendation), never just a missing intent. The
    # structured UI toggle arrives through trusted analysis options.
    fs_opt_out = (
        feature_selection_opt_out_requested(intent_text)
        or options.get("feature_selection_opt_out") is True
    )
    if fs_opt_out:
        explicit_feature_selection_recommendation = False

    # "Analyze without a target" must never fall back to the stored
    # supervised target: without an explicit unsupervised operation the
    # request needs clarification, not a full supervised pipeline.
    targetless_requested = bool(re.search(
        r"\bwithout\s+(?:a\s+)?(?:target|label|outcome)\b"
        r"|\bno\s+target\s+column\b"
        r"|(?:بدون|من\s+دون|من\s+غير)\s+(?:هدف|تارجت|target)",
        intent_text, re.IGNORECASE,
    ))
    needs_targetless_clarification = False
    # Only intervene when a stored target would be silently used against
    # the explicit request; with no stored target the existing
    # missing-target flow already asks before training.
    if targetless_requested and current_target and not (
        explicit_clustering or explicit_anomaly or explicit_dr or explicit_composition
    ):
        needs_targetless_clarification = True
        run_requested = False
        train_requested = False
        explicit_target = None
        current_target = None

    if modality == "image":
        return _image_request_plan(
            session_id=session_id,
            mode=mode,
            intent_text=intent_text,
            denied=denied,
            asks_for_explanation=asks_for_explanation,
            explicit_report=explicit_report,
            approved_image_training=approved_image_training,
        )

    # Two distinct expensive operations in one message: clarify instead
    # of silently dropping one of them. DR+clustering composition and
    # run+report are already handled as single intents above/below.
    _requested_ops = {
        name for name, flag in (
            ("clustering", explicit_clustering),
            ("anomaly", explicit_anomaly),
            ("train", train_requested),
        ) if flag
    }
    needs_multi_intent_clarification = (
        len(_requested_ops) > 1 and not explicit_composition
    )
    if needs_multi_intent_clarification:
        explicit_clustering = False
        explicit_anomaly = False
        train_requested = False

    guidance = _read_only_guidance_intent(intent_text, denied, modality="tabular")
    if guidance is not None:
        intent, tool = guidance
        allowed = {tool}
        order = (tool,)
        expensive = False
    elif explicit_feature_selection_recommendation:
        intent = "recommend_feature_selection"
        allowed = set(BASE_TOOLS | {"recommend_feature_selection"})
        order = ("inspect_dataset", "recommend_feature_selection")
        expensive = False
    elif approved_composition:
        intent = "run_composition"
        allowed = set(BASE_TOOLS | {"run_composition"})
        order = ("inspect_dataset", "run_composition")
        expensive = True
    elif explicit_composition:
        intent = "plan_composition"
        allowed = set(BASE_TOOLS | {"propose_composition_plan"})
        order = ("inspect_dataset", "propose_composition_plan")
        expensive = False
    elif approved_dimensionality_reduction:
        intent = "run_dimensionality_reduction"
        allowed = set(BASE_TOOLS | {"run_dimensionality_reduction"})
        order = ("inspect_dataset", "run_dimensionality_reduction")
        expensive = True
    elif explicit_dr and explicit_plan:
        intent = "plan_dimensionality_reduction"
        allowed = set(BASE_TOOLS | {"propose_dimensionality_reduction_plan"})
        order = ("inspect_dataset", "propose_dimensionality_reduction_plan")
        expensive = False
    elif explicit_dr and _explicit_dr_execution(intent_text):
        intent = "run_dimensionality_reduction"
        allowed = set(BASE_TOOLS | {"run_dimensionality_reduction"})
        order = ("inspect_dataset", "run_dimensionality_reduction")
        expensive = True
    elif explicit_target_change:
        intent = "change_target"
        if explicit_target:
            allowed = set(BASE_TOOLS | {"set_target_column"})
            order = ("inspect_dataset", "set_target_column")
        else:
            allowed = set(BASE_TOOLS)
            order = ("inspect_dataset",)
        expensive = False
    elif explicit_kaggle:
        intent = "load_kaggle_dataset"
        allowed = set(BASE_TOOLS | {"load_from_kaggle"})
        order = ("load_from_kaggle", "inspect_dataset")
        expensive = True
    elif explicit_clustering:
        intent = "run_clustering"
        allowed = set(BASE_TOOLS | {"run_clustering"})
        order = ("inspect_dataset", "run_clustering")
        expensive = True
    elif explicit_anomaly:
        intent = "run_anomaly_detection"
        allowed = set(BASE_TOOLS | {"run_anomaly_detection"})
        order = ("inspect_dataset", "run_anomaly_detection")
        expensive = True
    elif run_requested and explicit_report:
        intent = "run_full_analysis_and_report"
        allowed = set(BASE_TOOLS | {"rerun_pipeline"})
        order = ("inspect_dataset", "rerun_pipeline")
        expensive = True
    elif run_requested:
        intent = "run_full_analysis"
        allowed = set(BASE_TOOLS | {"rerun_pipeline"})
        order = ("inspect_dataset", "rerun_pipeline")
        expensive = True
    elif train_requested:
        intent = "train_models"
        allowed = set(BASE_TOOLS | TRAIN_TOOLS)
        order = ("inspect_dataset", "train_models")
        expensive = True
    elif explicit_plan:
        intent = "prepare_plan"
        allowed = set(BASE_TOOLS | {"propose_plan"})
        order = ("inspect_dataset", "propose_plan")
        expensive = False
    elif explicit_profile:
        intent = "profile_dataset"
        allowed = set(BASE_TOOLS | {"run_eda"})
        order = ("inspect_dataset", "run_eda")
        expensive = False
    elif explicit_report:
        intent = "generate_report"
        allowed = set(BASE_TOOLS | {"generate_report"})
        order = ("get_session_status", "generate_report")
        expensive = True
    elif _COMPARE_RESULTS.search(intent_text) and not asks_for_explanation:
        intent = "compare_existing_results"
        allowed = set(BASE_TOOLS)
        order = ("get_session_status",)
        expensive = False
    elif _PREDICTION.search(intent_text) and not asks_for_explanation:
        intent = "request_prediction"
        allowed = set(BASE_TOOLS)
        order = ("get_session_status",)
        expensive = False
    else:
        intent = "answer_or_retrieve"
        allowed = set(BASE_TOOLS)
        order = ("get_session_status", "inspect_dataset")
        expensive = False

    requested_target = explicit_target or None
    requested_task = (
        "targetless_composition" if intent in {"run_composition", "plan_composition"}
        else "dimensionality_reduction" if intent in {"run_dimensionality_reduction", "plan_dimensionality_reduction"}
        else "clustering" if intent == "run_clustering" else options.get("task_type") or _explicit_task_type(intent_text)
    )
    target = requested_target or current_target
    missing: list[str] = []
    if intent == "prepare_plan" and not target:
        allowed.discard("propose_plan")
        order = ("inspect_dataset",)
    if intent == "change_target" and not requested_target:
        missing.append("exact target column name")
    if intent in {"run_full_analysis", "run_full_analysis_and_report", "train_models", "prepare_plan"} and not target:
        missing.append("target column must be selected from Task 07 suggestions before training")
    if intent == "request_prediction":
        missing.append("prediction execution is not available as a Pipeline Agent tool")
    if needs_targetless_clarification:
        missing.append(
            "targetless operation choice (clustering, anomaly detection, or "
            "dimensionality reduction) or a target column"
        )
    if needs_multi_intent_clarification:
        missing.append("which single operation to run first")

    return RequestPlan(
        intent=intent,
        mode=mode,
        session_id=session_id,
        target_column=target,
        task_type=requested_task,
        allowed_tools=frozenset(allowed),
        execution_order=order,
        missing_information=tuple(missing),
        requires_expensive_execution=expensive,
        approved_dimensionality_reduction=approved_dimensionality_reduction,
        approved_composition=approved_composition,
        feature_selection_opt_out=fs_opt_out,
    )
