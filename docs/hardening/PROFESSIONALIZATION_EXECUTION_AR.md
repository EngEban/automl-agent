# تنفيذ تحسينات الاحترافية — الموجة 1 (2026-12-25)

فرع: `feature/professionalization-wave-1` فوق `feature/hardening-final-review` (`7a83f31`).
بطلب المستخدم 2026-12-25: تنفيذ بنود `PROFESSIONALIZATION_ROADMAP_AR.md` بالترتيب الموصى به، P0 أولاً.
لا دفع إلى GitHub في هذه الموجة (بطاقة موافقة GitHub تحتاج المستخدم حاضراً)؛ لا merge ولا نشر.

## 1. Quota بايتات تخزين لكل مستخدم — منفّذ
- إعداد `MAX_STORAGE_BYTES_PER_USER` (افتراضي 5 GiB) بجانب quota العدد (100).
- يُفرض في `_finish_create` تحت قفل صف المستخدم نفسه (ذرية لكل مستخدم ضد الاستيرادات المتزامنة):
  فحص مسبق قبل كتابة الكاش، ثم فحص دقيق بعد كتابة `raw.pkl` والتوقيع يشمل بايتات مجلد
  الجلسة الجديد + ملف الرفع الأصلي؛ التجاوز يرجع HTTP 429 وينظّف المجلد الجديد.
- المحسوب (`user_storage_usage_bytes`، إزالة تكرار بالمسار المحلول، بلا تتبع symlinks):
  كل ملف عادي تحت مجلدات جلسات المستخدم (كاش البيانات، artifacts التشغيل، notebooks،
  تنزيلات Kaggle)، ملف الرفع الأصلي، وملفات artifacts المسجلة داخل جذور التخزين المضبوطة.
- غير المحسوب بصدق: صفوف/JSON قاعدة البيانات، Redis/Celery، ملفات staging المؤقتة،
  ملفات خارج جذور التخزين، وartifacts ينشئها تشغيل بعد الاستيراد (تُلتقط عند الاستيراد
  التالي؛ لا يوجد حجز مسبق لحجم مخرجات التشغيل).
- ملفات: `backend/app/config/settings.py`، `backend/app/services/session_service.py`،
  `backend/tests/test_professionalization_wave1.py`، `docs/SETUP.md`.
- اختبار: `pytest tests/test_professionalization_wave1.py tests/test_final_review_hardening.py`
  → **6 passed**. يشمل عدّاً دقيقاً بلا تكرار، رفضاً مع تنظيف كامل، وقبولاً تحت الحد.
- مخاطر متبقية: مسح مجلدات عند كل استيراد (O(files) للمستخدم)؛ تشغيل واحد ضخم قد يتجاوز
  الحد بين استيرادين.

## 2. Observability أساسية آمنة — منفّذ
- سجل metrics داخل العملية بلا تبعيات جديدة (`backend/app/services/metrics.py`):
  `http_requests_total{method,route,status}` وhistogram زمن استجابة وuptime، بصيغة Prometheus.
  الـroute هو قالب المسار فقط — لا ids ولا query ولا بيانات مستخدمين/أسرار.
- `GET /metrics` يتبع قاعدة API docs: متاح محلياً، و404 في أي deployment بعيد ما لم
  يُضبط `ENABLE_METRICS=true` صراحة (عندها يلزم تحكم شبكي؛ غير مصادق).
- وثيقة `docs/operations/OBSERVABILITY.md`: شرح وتنبيهات مقترحة (5xx، p95، readiness، 429).
- اختبار: `pytest tests/test_professionalization_wave1.py tests/test_api_visibility.py`
  → **7 passed** (عدّ/زمن، محلي 200، بعيد 404، تفعيل صريح 200).
- حدود بصدق: عدّادات لكل عملية وتتصفر عند إعادة التشغيل؛ لا tracing بعد؛ التنبيهات
  تحتاج Prometheus خارجي لتصبح فعالة.

## 3. Backup/restore مجرّب محلياً — منفّذ
- `backend/scripts/backup_restore_drill.py`: أوامر `drill/backup/restore/verify`.
  نسخ SQLite بـonline backup API + شجرة storage (مع `.sig.json`)، manifest فيه
  SHA-256 لكل ملف وعدّ سجلات كل جدول؛ الاستعادة ترفض الكتابة فوق قاعدة موجودة أو
  storage غير فارغ، وتتحقق من النسخة المستعادة نفسها لا من النسخة الاحتياطية فقط.
- تشغيل فعلي: `python scripts/backup_restore_drill.py drill` →
  `{"status": "ok", "table_counts": {"sessions": 1, "users": 2}, "files_verified": 3}`.
- اختبار آلي: roundtrip + كشف عبث بالملفات + رفض overwrite → **1 passed**.
- حدود بصدق: أداة تحقق على بيانات disposable؛ لا جدولة ولا تخزين خارجي، ونسخ
  PostgreSQL الإنتاجي يبقى `pg_dump` حسب RUNBOOKS (لم يُجرَّب هنا لغياب staging).

## 4. Load/failure simulation محلي — منفّذ
- `backend/scripts/load_simulation.py`: harness داخل العملية عبر TestClient/ASGI فقط،
  بلا أي وسيط URL فلا يستطيع الوصول لأي خدمة خارجية؛ حدود صارمة (≤5000 طلب، ≤50 تزامن).
  سيناريوهات: `/health`، `/metrics`، ومسار غير موجود (فشل 404 مضبوط).
- تشغيل فعلي 300 طلب/تزامن 10: **165.1 طلب/ثانية**، p50 ‏57.9ms، p95 ‏92.3ms،
  max ‏151.6ms، الحالات 100×200 لكل من health/metrics و100×404 للمسار الخاطئ.
- اختبار آلي (30 طلباً + رفض تجاوز الحد) ضمن `test_professionalization_wave1.py`.
- حدود الاستنتاج بصدق: زمن TestClient/threading يهيمن على الأرقام، ولم تُمرَّن
  قاعدة بيانات/Redis/Celery/تدريب؛ هذا فحص سلامة سطح رخيص لا قياس سعة إنتاج.

## 5. Per-class metrics + confusion drill-down — منفّذ
- Backend: `_per_class_evaluation` في trainer يحسب precision/recall/F1/support لكل فئة
  ومصفوفة ارتباك من holdout (اتحاد الفئات الحقيقية/المتوقعة، فالفئة التي لا يتنبأ بها
  النموذج أبداً تظهر بـrecall=0)، ويُخزَّن في `evaluation.per_class` و
  `evaluation.confusion_matrix` — خارج قاموس metrics الرقمي حتى لا تنكسر العقود،
  ولا يؤثر في اختيار النموذج. حد أمان: أكثر من 100 فئة → يُتخطى التقرير التفصيلي.
- Frontend: parsing متحقق في `results-state.ts` (يرفض الأشكال المشوهة) وجدولا
  per-class وconfusion في قسم holdout بصفحة النتائج.
- اختبارات: backend per-class (قيم دقيقة + فئة غير متوقعة + حد 100) **1 passed**؛
  frontend `node --test tests/results-reports-state.test.mjs` **11 passed**.

## 6. Python lockfile مع hashes — منفّذ
- `backend/requirements.lock.txt` (3212 hash) و`backend/requirements-dev.lock.txt`
  (3240 hash) مولّدة بـ`pip-compile --generate-hashes` (Python 3.12).
- كشف التوليد تعارضاً حقيقياً: `pytest==8.3.2` لا يتوافق مع `pytest-asyncio==1.5.0`
  (يتطلب pytest≥8.4)؛ رُفع pin إلى `pytest==8.4.2` وهو الحد الأدنى المتوافق.
- تحقق فعلي: `pip install --dry-run --ignore-installed --no-deps --require-hashes
  -r requirements.lock.txt` نجح وحلّ كل الحزم مع فحص hashes.
- ملاحظة: الـlockfile يعكس حلّاً على Python 3.12؛ إعادة توليده واجبة مع أي تغيير pin
  (موثق في SETUP). لم تُبدَّل طريقة تثبيت Docker/CI بعد — خطوة تالية بعد دفع الفروع.

## 7. Group/time splits — تصميم مكتوب، تنفيذ مؤجل
- `docs/hardening/GROUP_TIME_SPLITS_DESIGN_AR.md`: عقد إعدادات متوافق خلفياً،
  holdout/CV حسب الاستراتيجية، ضوابط تسرب، وخطة تنفيذ مرحلية.
- لم يُنفَّذ في هذه الموجة عمداً: يمس الإعدادات والـAgent والواجهة والتقارير معاً،
  ونصف تنفيذ في نهاية موجة P0 أخطر من تأجيله موثقاً للموجة التالية.

خارج الموجة: CI/Docker staging على GitHub (موافقة مستخدم)، i18n كامل، workspaces،
API keys، ONNX، إشعارات بريد، desktop app.

## التحقق النهائي للموجة
- Ruff (`ruff check app tests scripts`): ناجح.
- Backend full suite: **1563 passed, 7 skipped, 88 warnings** (339.31s).
- Frontend: **258/258** Node tests، lint، typecheck، production build: ناجحة كلها.
- Docker/E2E/PostgreSQL staging: لم تُنفذ محلياً (Docker غير متاح) — تبقى بوابة GitHub/staging.
- الشجرة نظيفة على `feature/professionalization-wave-1` بعد commit التوثيق النهائي.

## الخطوة التالية المقترحة
1. بموافقة GitHub من المستخدم: دفع الفروع المتراكبة بالترتيب (P2.2 ← hardening
   phases ← final-review ← professionalization-wave-1) وفتح PRs وتشغيل CI/Docker.
2. تجربة staging + PostgreSQL backup/restore حقيقية على بيانات disposable.
3. الموجة التالية: تنفيذ group/time splits حسب التصميم، ثم onboarding/query cache.
