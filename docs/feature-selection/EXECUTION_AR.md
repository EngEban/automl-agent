# سجل تنفيذ Melyron Feature Selection

## Baseline

- الفرع: `feature/feature-selection-roadmap`، نقطة البدء `dd4d86d`، شجرة نظيفة.
- Baseline المُبلَّغ قبل البدء: 59 اختبار Feature Selection مركّزاً ناجحاً بـ`../../venv/bin/python` من `backend`.
- تحقق محلي قبل التعديل: `tests/test_feature_selection_shadow.py` + `tests/test_core_execution_service.py` = **27 passed / 0 failed / 0 skipped**.
- مرجع الفجوات: تقرير التدقيق `AUDIT_AR.md` قسم P0 (Shadow ~70%: البنية موجودة لكن التسجيل غير مربوط إنتاجياً).

## P0 — Shadow Mode Foundation (إغلاق فجوات)

### موجود قبلاً

- `resolve_feature_selection` نقي وحتمي بقواعد R0–R4 و`POLICY_VERSION="1"`، على قسم التدريب فقط دون fit.
- دعم `feature_selection_shadow_request` في `trainer.train_and_evaluate` دون لمس pipeline، مختبَر وحدوياً.
- `compute_dataset_fingerprint` (SHA-256 canonical) و`build_original_feature_map` من بيانات fitted metadata.
- سجل تنفيذ Auto في Simple (`feature_selection_execution`) مع fingerprint.

### نُفِّذ في هذه المرحلة

1. **تفعيل Shadow إنتاجياً**: في `core_execution_service._execute_training`، عندما لا يُطبَّق Simple Auto فعلياً (إعداد يدوي، Advanced، Standard، إلخ) يُمرَّر `feature_selection_shadow_request` (مع `cv_folds` وعلم الإعداد اليدوي وfingerprint محسوب بـ`_shadow_fingerprint` غير الحاجب) إلى الـtrainer. القرار يُحسم read-only على قسم التدريب الخارجي ولا يدخل pipeline ولا يغيّر النتائج/المقاييس (مختبَر بمقارنة baseline مقابل shadowed: `results` و`best_score` و`final_test_metrics` متطابقة، ولا خطوة `feature_selection` في الـpipeline).
2. **حفظ سجل Shadow**: يُحفظ في state الجلسة (بدل حذفه)، و`training_results.json`، وحزمة الـartifact، و`ModelVersion.metrics_json`، و`Experiment.config_json`، ويُرجَع في نتيجة التنفيذ. السجل يحمل: القرار (`config`) + السبب (`decision_reason`) + القاعدة (`policy_rule_id`) + `policy_version` + `dataset_fingerprint` + الخريطة الكاملة + `applied=False` + حالة `resolved`/`unavailable`. سجل قديم من run سابق لا يبقى: state يعكس آخر run (إما execution أو shadow). عند غياب fingerprint من الـcaller يُسجَّل `unavailable/not_supplied_by_caller` بدل التخمين، وفشل الـresolver يُسجَّل `unavailable` دون حجب التدريب.
3. **حقول ميتة مضللة**: أُزيل `fallback_attempts` و`benchmark_reference` من `ResolvedFeatureSelectionConfig` ومن `to_dict()` (لا مستهلك لهما؛ المحاولات الفعلية في سجل التنفيذ `attempts`، ولا benchmark بعد). دلالة `applied` موثقة: مقترح الـresolver لا يُطبَّق أبداً (`False`)، والنسخة المحفوظة في سجل تنفيذ Auto تُضبط على القيمة الفعلية بعد fit حقيقي فقط — فلا ادعاء تطبيق لم يحدث، ولا `applied=False` مضللة عند تطبيق فعلي.
4. **`POLICY_VERSION`**: أُزيلت النسخة اليدوية `"1"` من `trainer.py`؛ يُستورد الثابت (و`SHADOW_POLICY_SOURCE`) من `feature_selection_resolution`.
5. **Original Feature Mapping**: أُزيل heuristic تحليل الأسماء `_source_feature_for_transformed_name` من `trainer.py`. ملخص FS اليدوي يستخدم الخريطة الكاملة من fitted metadata (`build_original_feature_map`) لحقل `source_feature` ويحفظها في `original_feature_mapping`؛ عند عدم التوفر `available=False` مع سبب و`source_feature=None` بدل التخمين. SFS يحفظ خريطة هوية دقيقة على مستوى الأعمدة الأصلية (`sfs_original_source_identity`). سجل Shadow يحمل الخريطة الكاملة من preprocessor الـpipeline الإنتاجية (telemetry لاحقة لا تؤثر في القرار). ملخص Auto يفضّل الخريطة المحفوظة في الملخص ويحفظها في `effective.original_feature_mapping`.

### ملفات

- `backend/app/services/core_execution_service.py`
- `backend/app/core/trainer.py`
- `backend/app/services/feature_selection_resolution.py`
- `backend/tests/test_core_execution_service.py` (اختبار تفعيل إنتاجي جديد + تأكيدات `applied`/mapping)
- `backend/tests/test_feature_selection_shadow.py` (تأكيدات fingerprint/mapping/غياب الحقول الميتة + اختبار mapping ضد heuristic)
- `docs/feature-selection/EXECUTION_AR.md` (هذا السجل)

### Migrations / API

- لا migrations: الحفظ في أعمدة JSON وملفات قائمة (`metrics_json`/`config_json`/state/bundle).
- لا تغيير في عقود API العامة ولا في frontend (لم يُلمس؛ Carbon & Citrus كما هي). إضافات JSON فقط: مفتاح `feature_selection_shadow` في نتيجة التنفيذ والسجلات، و`original_feature_mapping` في ملخص FS و`effective`، وحذف مفتاحين ميتين (`fallback_attempts`/`benchmark_reference`) من سجل السياسة المحفوظ بلا مستهلكين.

### اختبارات (من `backend` بـ`../../venv/bin/python`)

- مركّز P0: `pytest tests/test_feature_selection_shadow.py tests/test_core_execution_service.py -q` = **29 passed / 0 failed / 0 skipped** (كان 27 قبل اختبارين جديدين).
- ملفات FS الثمانية (training/chi2/L1/RFE/SFS/shadow/recommendation/lifecycle) = **238 passed / 0 failed / 0 skipped**.
- Ruff: `python -m ruff check app tests` = **All checks passed**.
- Backend full suite: `pytest tests -q` = **1565 passed / 0 failed / 7 skipped**.
- Frontend: لم يُلمس، فلم تُشغَّل اختباراته.

### مخاطر

- حجم السجلات: الخريطة الكاملة تُحفظ في عدة مخازن JSON؛ محدودة بعدد الأعمدة المحوّلة (سقف scored selectors القائم) لكنها تزيد حجم `metrics_json`/state في الجداول العريضة.
- Shadow يعمل في كل run غير Auto: تكلفة resolver تقديرية بلا fit + fingerprint مخزّن مؤقتاً لكل جلسة؛ الفشل غير حاجب.
- حذف مفتاحي السياسة الميتين يغيّر شكل JSON المحفوظ تاريخياً؛ لا مستهلك معروف، والقراءات القديمة تبقى صالحة.
- خريطة Shadow من preprocessor الإنتاجية بعد التدريب (telemetry)؛ قرار Shadow نفسه من قسم التدريب فقط قبل التدريب.

### قبول P0

- قرار مفسَّر (طريقة + سبب + قاعدة): **Passed** — يُسجَّل إنتاجياً الآن.
- لا تطبيق على التدريب في Shadow: **Passed** — `applied=False` ولا خطوة selector، مختبَر إنتاجياً ووحدوياً.
- لا تغيير نتائج Pipeline: **Passed** — مقارنة مباشرة baseline/shadowed متطابقة النتائج والمقاييس.
- ثبات القرار لنفس dataset/config: **Passed** — resolver حتمي (اختبارات قائمة).
- Fingerprint + ResolvedConfig + POLICY_VERSION: **Passed** — fingerprint داخل سجل Shadow، حقول ميتة أُزيلت، ثابت واحد للإصدار.
- Original Feature Mapping: **Passed** — خريطة كاملة في Shadow والملخص اليدوي وAuto، و`unavailable` بدل التخمين.

## P1 — Simple Auto Policy (إغلاق فجوات)

### موجود قبلاً

- Auto في Simple Agent فقط مع fallback مسجّل ورجوع baseline، وسجل `feature_selection_execution` بعد النجاح في state/artifact/`training_results.json`/`ModelVersion.metrics_json`/`Experiment.config_json`، وعرض نتيجة جزئي في Results.
- دلالة `applied` أُصلحت في P0 (المقترح `False`، والنسخة المحفوظة تُضبط بعد fit حقيقي)؛ تحققنا منها هنا وأكملناها في السجل قبل التنفيذ (planned دائماً `applied=False`).

### نُفِّذ في هذه المرحلة

1. **Opt-out يحترم نفي المستخدم**: كشف نفي عربي/إنجليزي في `planning.feature_selection_opt_out_requested` («درّب بدون اختيار ميزات»، «من دون اختيار الخصائص»، «لا تستخدم اختيار الميزات»، "train without feature selection"، "disable feature selection"؛ أُضيف `without`/`من دون` لقاموس النفي المشترك، والمقتبس لا يُعدّ تعليمة). العلم يصل Core بثلاثة مسارات متوافقة مع العقود: حقل `feature_selection_opt_out` في `ExecutionOptions`/`AnalysisOptions` (الخيار الوحيد المسموح في Simple؛ أي خيار آخر يبقى Advanced، والجمع مع إعداد يدوي مرفوض)، وسجل `feature_selection_opt_out` في `AnalysisRun.config_json` يكتبه الـAgent بعد التخطيط وقبل أي أداة، وخيار موثوق في أدوات `train_models`/`rerun_pipeline` يزيل أي selector مقترح من النموذج. عند opt-out داخل عقد Simple يُدرَّب baseline بلا Auto وبلا shadow، ويُسجَّل outcome=`opted_out` مع سبب أن الإيقاف بسبب نفي المستخدم ومصدره.
2. **حفظ Resolved Config قبل التنفيذ**: قبل أي محاولة تدريب يُحفظ قرار Auto في `AnalysisRun.config_json["feature_selection_auto_policy"]` (status=`planned`، طريقة/إعدادات/سبب/قاعدة/`policy_version`/fingerprint/`planned_fallback_chain`/`execution_provenance_id` رابطاً بـprovenance، و`applied=False`). فشل الحفظ يوقف التدريب قبل بدئه. بعد التنفيذ يُحدَّث السجل نفسه بالنتيجة الفعلية (status=`completed` + outcome + attempts + execution كامل)؛ وعند فشل التدريب يبقى القرار مع status=`failed` و`error_type` آمن والمحاولات التي حدثت، وعند الإلغاء status=`cancelled`. `Experiment.config_json["feature_selection"]` لم يعد `None` مضلّلاً عند تنفيذ selector: يحمل إعداد المحاولة الفعّالة (method + parameters).
3. **API projection**: Registry يعرض إسقاطاً allowlisted من سجل التنفيذ في `metrics.feature_selection_execution` و`training_configuration.feature_selection_execution` (سبب، fallback attempts بفئتها الآمنة، `policy_version`، parameters، excluded count، fingerprint) دون خريطة الميزات الكاملة أو `policy_inputs`. Report snapshot (`report_training_state`) وحمولة التقرير القياسية (`standard_tasks._safe_training_payload`) تمرّران `feature_selection_execution` بدل إسقاطه. ملخص Agent يذكر تطبيق selector (طريقة/قاعدة/إصدار) أو opt-out، ويحذّر عند رجوع baseline بعد فشل selectors؛ و`_confirmed_result_summary` يحمل السجل.
4. **واجهة قبل التشغيل**: أُصلح نص "No selector will be added" المضلّل: إفصاح صريح أن Simple قد يطبّق Auto selector مع تسجيل الطريقة والسبب والfallback، وأن Advanced/Standard بلا selector ما لم يُهيَّأ يدوياً. مفتاح «Turn off automatic feature selection» ضمن قسم Feature selection القائم (Carbon & Citrus كما هي) يرسل `feature_selection_opt_out` ويبقي التشغيل في Simple (`analysisModeForOptions`). عرض النتيجة أكمل: `policy_version` وparameters وexcluded count وfingerprint (مختصر) وحالة `opted_out`.

### ملفات

- Backend: `agents/pipeline_agent/{planning,agent,tools,executor}.py`، `schemas/{chat,execution_configuration}.py`، `services/{core_execution_service,model_registry,report_training_state,agent_response}.py`، `tasks/standard_tasks.py`
- Frontend: `types/api.ts`، `features/agent-workspace/{analysis-studio-state,analysis-studio-settings,agent-workspace-page}.tsx/ts`، `features/results/{results-state,results-page}.tsx/ts`
- اختبارات: `backend/tests/test_feature_selection_p1.py` (جديد)، تحديث عقد الحقول في `test_execution_configuration.py`، `frontend/tests/{analysis-studio-state,results-reports-state}.test.mjs`

### Migrations / API

- لا migrations: الحفظ في `config_json` وأعمدة JSON قائمة.
- عقد API: حقل اختياري جديد `feature_selection_opt_out` في analysis options (متوافق رجعياً، default `None`)، ومفتاح `feature_selection_execution` إضافي في Registry metrics/training_configuration وReport snapshot. لا حذف ولا تغيير دلالة قائمة؛ outcome جديد `opted_out` في سجل التنفيذ.

### اختبارات

- مركّز P1: `pytest tests/test_feature_selection_p1.py` = **18 passed / 0 failed / 0 skipped** (نفي عربي/إنجليزي، عقد Simple، أهلية، opt-out فعلي على إطار عريض، حفظ قبل التنفيذ مرئي أثناء التدريب، بقاء عند الفشل، projection، report snapshot).
- مركّز موسّع: P1 + core execution + shadow + model registry = **68 passed / 0 failed / 1 skipped**.
- Ruff: `python -m ruff check app tests` = **All checks passed**.
- Backend full suite: **1583 passed / 0 failed / 7 skipped** (أول تشغيل 1582/1/7؛ الفشل الوحيد كان عقد حقول `AnalysisOptions` المتوقع تحديثه بالحقل الجديد، أُصلح وأُعيد التشغيل كاملاً).
- Frontend node tests: `node --test tests/*.test.mjs` = **260 passed / 0 failed / 0 skipped**.
- Frontend lint (`eslint .`) وtypecheck (`tsc --noEmit`): ناجحان. Build (`next build` مع `NEXT_PUBLIC_API_BASE_URL` مضبوطاً كما يتطلب الإنتاج): ناجح؛ بدونه يفشل prerender كما قبل هذه المرحلة (متطلب بيئة قائم، لا علاقة له بـP1).

### مخاطر

- كشف النفي regex: صيغ غير مغطاة قد لا تُكتشف (المفتاح في الواجهة مسار مضمون)، وصيغ ملتبسة قد تفعّل opt-out خطأً — أثره محافظ (baseline بلا selector) ومسجّل بسبب واضح.
- سجل القرار في `config_json` يكبر مع execution الكامل عند الاكتمال (يشمل خريطة الميزات)؛ محدود بسقوف metadata القائمة.
- تحديث السجل بعد التدريب best-effort: فشله لا يُفشل التدريب، ويبقى سجل `planned` قبل التنفيذ هو المرجع.
- Auto ما يزال Simple Agent فقط؛ Standard AutoML بلا Auto (خارج نطاق P1 كما في التدقيق).

### قبول P1

- Auto في Simple لclassification/regression دون اختيار يدوي: **Passed** (قائم، لم يُكسر).
- طريقة متوافقة مع المهمة فقط: **Passed** (قائم).
- Fallback واضح مسجّل + رجوع baseline: **Passed** (قائم + يصل Registry/Agent الآن).
- حفظ resolved config قبل التنفيذ: **Passed** — على Training Run قبل التدريب، يبقى عند فشل/إلغاء، مرتبط بـprovenance.
- إظهار السبب والنتيجة في Results: **Passed** — إفصاح وتحكم قبل التشغيل، وسبب/policy_version/parameters/excluded/fingerprint بعد التشغيل.
- قابلية إعادة إنتاج: **Passed** ضمن النطاق — القرار والfingerprint والسلسلة المخططة والفعلية محفوظة حتى عند الفشل.
- احترام نفي المستخدم: **Passed** — عربي/إنجليزي + مفتاح واجهة، مسجّل كـ`opted_out`.

## P2 — Advanced Auto Recommendation (إغلاق فجوات)

### موجود قبلاً

- Backend lifecycle كامل (pending/approved/rejected/expired/stale/consumed) مع persistence وfreshness وموافقة صريحة وsingle-use، واختيار Advanced يدوي كامل بـ9 طرق.
- فجوات التدقيق: لا واجهة توصية، احتراق الموافقة عند فشل التدريب، `planned_fallback_chain` لا تُنفَّذ، `training_run_id` بلا FK/unique، لا اختبارات concurrency.

### نُفِّذ في هذه المرحلة

1. **واجهة توصية Advanced كاملة** داخل قسم Feature selection القائم (Carbon & Citrus، بلا mode ثالث وبلا نظام موازٍ وبلا mock): types وservice على endpoints القائمة، طلب توصية auto أو اقتراح الإعداد اليدوي للموافقة، عرض الطريقة/الإعدادات/السبب/applicability/قاعدة ونسخة السياسة/العرض التقديري/fingerprint مختصر/الانتهاء وخطة المحاولات المعلنة كاملة، موافقة صريحة ورفض وتحديث حالة، وحالات lifecycle كلها بما فيها reserved والمحرَّرة. الموافقة تُرفق بتشغيل Advanced التالي عبر `analysis_options.feature_selection_recommendation_id` (حقل جديد متوافق رجعياً، حصري ضد الإعداد اليدوي وopt-out، موثوق من خيارات المستخدم فقط لا من مقترحات النموذج)؛ تغيير الإعدادات بعد الموافقة يحذّر ويمنع الإرسال، وStandard AutoML يرفض صراحة بدل تجاهل الموافقة بصمت. اليدوي المباشر بقي كما هو مع تسجيله القائم.
2. **تنفيذ planned_fallback_chain فعلياً**: الخطة المعلنة عند الموافقة (`planned_fallback_attempts`: المعتمد أولاً، بدائل مشتقة حتمياً بنفس اشتقاق Simple Auto، baseline أخيراً؛ MI تُحذف عند تجاوز ميزانية dense) هي ما ينفّذه Core عبر مساعد محاولات مشترك مع P1. كل محاولة مسجلة (طريقة/إعدادات/حالة/مرحلة وفئة فشل/توقيت)، والfallback ظاهر في outcome (`selector_applied_after_fallback`/`baseline_after_selection_failures`) و`fallback_used`، ويصل Results وRegistry وExperiment/ModelVersion. سجل الخطة يُحفظ على الـrun قبل التدريب ويُحدَّث completed/failed/cancelled. الاقتراح اليدوي عبر lifecycle يخوّل نفسه فقط: فشله يُفشل التدريب ويحرّر الموافقة دون استبدال صامت. عند رجوع baseline يوثّق Experiment `feature_selection=None` لا الإعداد المعتمد غير المستخدم.
3. **Reserved/release**: حالة `reserved` جديدة؛ الموافقة تُحجز للrun عند بدء التدريب بعد إعادة فحص freshness كاملة، وتُستهلك نهائياً (`consumed`) بعد نجاح التدريب فقط. الفشل/الإلغاء/needs_input يحرّرها إلى `approved` (أو `expired` إن انقضى TTL) مع `released_at`/`release_reason` و`last_training_run_id` و`reservation_count`، وتعود قابلة للاستخدام لنفس الشروط مع إعادة فحص freshness عند الحجز التالي (مختبَر: تغيير dataset بعد التحرير → stale). الحجز لنفس run idempotent، ولغيره مرفوض؛ انهيار بين نهاية التدريب والانتقال يُسترد كسولاً من حالة الـrun النهائية (failed/cancelled → تحرير، completed → استهلاك). منع الاستخدام المزدوج المتزامن: أقفال صفوف + conditional updates + unique على `training_run_id`.
4. **Migration `b7c2e91a4f08`** (بعد `e3f6a8c1d204`): `training_run_id` FK حقيقي إلى `analysis_runs` (SET NULL) + unique index + check يربط الحالة بالرابط + أعمدة reserved/released/reason/count/last run. تنظيف محافظ قبل القيود بلا حذف صفوف: روابط يتيمة تُصفَّر مع بقاء الحالة والتاريخ، تكرارات نفس الـrun يحتفظ الأقدم بالرابط، رابط على غير consumed يُصفَّر. Downgrade يعيد reserved إلى approved ويحذف الجديد. مختبَرة upgrade/downgrade على SQLite disposable ببيانات يتيمة/مكررة.
5. **اختبارات concurrency**: سباقات حجز مزدوج لrunين، موافقة مقابل رفض، finalize مقابل release — على SQLite ملفي باتصالات منفصلة (conditional updates هي آلية الذرية هناك). **حدّ صريح: لا PostgreSQL متاحة في بيئة التنفيذ**، فلم تُشغَّل السباقات عليها؛ نفس الاختبارات تعمل على PostgreSQL disposable عند ضبط `FEATURE_SELECTION_TEST_DATABASE_URL` + `FEATURE_SELECTION_TEST_DATABASE_DISPOSABLE=1` حيث يضيف `SELECT FOR UPDATE` طبقة القفل.
6. **إصلاحات صغيرة ضمن النطاق**: rollback صريح عند رفض انتقالات approve/reject/reserve فلا تبقى أقفال؛ applicability غير القابلة تُرفض عند الإنشاء بسبب واضح بدل pending ثم stale؛ endpoints التوصية دخلت rate-limit المسارات المكلفة القائم؛ إسقاط Registry وResults يعرضان مصدر `advanced_recommendation` وfallback؛ تحديث `docs/feature-selection-recommendations.md` ليعكس persistence وlifecycle وreserved/release وfallback.

### ملفات

- Backend: `db/models.py`، migration جديدة، `schemas/{chat,feature_selection_recommendation}.py`، `services/{feature_selection_recommendation,feature_selection_resolution,core_execution_service,execution_configuration,model_registry,rate_limit}.py`، `agents/pipeline_agent/{agent,executor,planning}.py`
- Frontend: `types/api.ts`، `feature-selection-recommendation-{api,state,panel}` جديدة، `analysis-studio-settings.tsx`، `agent-workspace-page.tsx`، `results-{state,page}`، `globals.css`
- اختبارات: `backend/tests/test_feature_selection_p2.py` (جديد، 15)، تحديث lifecycle وعقد الحقول، `frontend/tests/feature-selection-recommendation-state.test.mjs` (جديد، 6) وتحديث توقع Results
- Docs: `docs/feature-selection-recommendations.md`، هذا السجل

### Migrations / API

- Migration واحدة جديدة `b7c2e91a4f08` كما أعلاه؛ لا تغيير في تاريخ مطبّق.
- عقد API إضافي متوافق رجعياً: `planned_fallback_attempts` وحقول reserved/released/count/last run في استجابة التوصية، حالة `reserved` و`execution_status=reserved_for_training`، وحقل `feature_selection_recommendation_id` اختياري في analysis options. لا حذف ولا تغيير دلالة قائمة عدا دلالة الاستهلاك المحسومة (reserved ثم consumed بعد النجاح).

### اختبارات

- مركّز P2 backend: `pytest tests/test_feature_selection_p2.py` = **15 passed / 0 failed / 0 skipped** (release/reuse/freshness/expiry/recovery/FK-unique/applicability/خطة محاولات/fallback لبديل وbaseline عبر Core/3 سباقات concurrency/migration).
- مركّز موسّع: P2 + lifecycle + recommendation + P1 + core execution + rate limit = **71 passed / 0 failed / 0 skipped**.
- Ruff: `python -m ruff check app tests` = **All checks passed**.
- Backend full suite: **1598 passed / 0 failed / 7 skipped** (أول تشغيل 1597/1/7؛ الفشل الوحيد عقد حقول `AnalysisOptions` المتوقع تحديثه بالحقل الجديد، أُصلح وأُعيد التشغيل كاملاً).
- Frontend node tests: `node --test tests/*.test.mjs` = **266 passed / 0 failed / 0 skipped** (كان 260).
- Frontend lint (`eslint .`) وtypecheck (`tsc --noEmit`): ناجحان. Build (`next build` مع `NEXT_PUBLIC_API_BASE_URL`): ناجح.

### مخاطر

- سباقات PostgreSQL غير مشغَّلة لعدم توفر بيئة disposable هنا (موثق أعلاه)؛ الحماية تعتمد conditional updates وunique index إضافة إلى أقفال الصفوف.
- كل محاولة fallback تعيد التدريب كاملاً كما في P1 (حتى 4× تكلفة) — مقصود ومسجّل وظاهر للمستخدم قبل الموافقة في الخطة المعلنة.
- الموافقة المحرَّرة تبقى صالحة حتى TTL الأصلي (ساعتان من الإنشاء)؛ إعادة الحجز تعيد فحص freshness لكنها لا تمدد الانتهاء.
- لوحة التوصية لا تستعيد توصية سابقة بعد إعادة تحميل الصفحة (لا list endpoint)؛ الموافقة غير المستخدمة تنتهي بـTTL، والتشغيل المرتبط بها يظهر في Results/Registry.

### قبول P2

- توصيات Manual/Auto معروضة بأسباب وإعدادات: **Passed** — واجهة كاملة على endpoints القائمة.
- لا تنفيذ دون موافقة صريحة: **Passed** لمسار التوصية؛ اليدوي المباشر باقٍ بقرار محسوم مع تسجيل كامل.
- الموافقة لا تُستهلك مرتين: **Passed** — حجز ذري + unique + سباقات مختبَرة (SQLite؛ PostgreSQL غير متاحة هنا).
- لا تطبيق على dataset متغيرة: **Passed** — freshness عند الموافقة والحجز وإعادة الحجز بعد التحرير.
- ربط dataset/run ودورة حياة متتبعة: **Passed** — FK وunique وreserved/released/consumed بسجل تدقيق.
- ربط الواجهة بلا نظام موازٍ: **Passed** — داخل Advanced وقسم Feature selection القائم، بلا mode ثالث.
- استرداد عند فشل التدريب وتنفيذ fallback: **Passed** — release/reuse وfallback chain منفذة ومسجلة ورجوع baseline أخيراً.

## P3 — Benchmark Backend

### موجود قبلاً

- Preview متزامن `explore_features`/`_selection_comparison` في `core/feature_explorer.py`: مقارنة استكشافية لست طرق على قسم التدريب مع حجز holdout، بلا أداء نموذج CV ولا stability ولا حفظ ولا إلغاء.
- لا جداول/API/Celery/محرك benchmark؛ `benchmark_reference` أُزيل في P0 لعدم وجود مستهلك.
- بنية قابلة لإعادة الاستخدام: pipeline الـtrainer (`_pipeline`/`_split_data`/`_cv_configuration`/`_calculate_metrics`)، الطرق التسع في `core/feature_selection.py` مع نماذج تكلفة SFS/RFE، fingerprint الـdataset، lifecycle التوصية P2، rate limit المسارات المكلفة، ونمط lease/heartbeat.

### نُفِّذ في هذه المرحلة

1. **نموذج بيانات ومigration `c4d8f2a61b93`** (بعد `b7c2e91a4f08`، رأس Alembic وحيد): ثلاث جداول `feature_selection_benchmarks` و`feature_selection_benchmark_candidates` و`feature_selection_benchmark_fold_results`. ملكية بنيوية عبر composite FKs: benchmark←(session,user)، candidate←(benchmark,session,user)، fold←(candidate,benchmark)، وربط الاعتماد candidate←recommendation بنفس (session,user) عبر unique constraint جديد على التوصيات. Unique idempotency لكل مالك، unique (benchmark,position) و(benchmark,configuration_fingerprint) و(candidate,fold) وrecommendation link، وcheck constraints للحالات والطريقة التسع+baseline وfingerprint وprogress والوحدات. إعدادات كل candidate محفوظة، وfingerprints للـdataset والـconfig والـbenchmark (dataset+config+schema) محفوظة، وروابط session/user وrecommendation (ومنه training run عند الحجز/الاستهلاك). Downgrade يحذف الجداول الثلاثة والـunique constraint. مختبَرة upgrade/downgrade/upgrade على SQLite disposable مع فحص check/composite FK فعلياً، وتوليد DDL PostgreSQL offline ناجح. **حدّ صريح: لا PostgreSQL متاحة في بيئة التنفيذ** (لا خادم ولا docker)، فلم تُشغَّل الـmigration عليها فعلياً.
2. **محرك مقارنة عادل** (`core/feature_selection_benchmark.py`): baseline بلا FS يُضاف خادمياً + الإعدادات المطلوبة من الطرق التسع فقط، نفس النموذج الواحد ونفس preprocessing blueprint ونفس CV folds (مُجسَّدة مرة واحدة بـseed مسجل، stratified للتصنيف) ونفس scoring، عبر `_pipeline` الـtrainer نفسه فتُfit المعالجة والاختيار داخل كل fold على train فقط. المحرك لا يستلم إلا قسم التدريب؛ الـholdout محجوز ومُعلن (`holdout_rows_used_for_selection=0`) ولا يُستخدم لاختيار الأفضل. قياسات: mean/std (عينة) وقيم folds لكل metric مناسب للمهمة، stability (selection frequency وmean pairwise Jaccard)، عدد ميزات مختارة mean/min/max، runtime لكل candidate/fold، rank حتمي (metric ثم ميزات أقل ثم runtime ثم position)، و`fold_signature` لكل fold يثبت تطابق الـfolds بين candidates. خطأ candidate معزول ومسجل (`partial_success` عند نجاح البعض) ولا يُفشل الكل إلا خطأ بنيوي/إلغاء/فقدان lease/انتهاء ميزانية الوقت.
3. **حدود موارد محافظة قابلة للضبط** (`FS_BENCHMARK_*` في settings، بلا overrides من الطلب): candidates ‏6+baseline، folds ‏5، صفوف 50,000، أعمدة ميزات 300، runtime ‏1,800 ثانية لكل محاولة (deadline تعاوني بين folds/candidates)، ذاكرة مقدرة 512MB، SFS ‏20,000 fit مقدرة عبر كل الـfolds (فوق cap الـfit الواحد القائم)، RFE ‏250 دورة إزالة مقدرة عبر الـfolds (فوق cap الدورات لكل fit). التجاوز رفض صريح 422 قبل الإدراج مع السبب والحد، وقرب الميزانية/حد عرض 300 للطرق المسجَّلة تحذيرات صريحة في `config.warnings` وتقديرات في `config.resource_estimates`. Quota: benchmark نشط واحد لكل مستخدم و20 يومياً (429)، وrate limit المسارات المكلفة القائم يغطي `/api/feature-selection/` كله.
4. **Celery**: مهمة `run_feature_selection_benchmark_task` مسجلة في الـworker، `acks_late`+`reject_on_worker_lost` لإعادة التسليم عند موت العامل. Lease في قاعدة البيانات (`lease_attempt_id`+`heartbeat_at` مع خيط heartbeat وتجديد عند كل كتابة تقدم) يسيّج كل كتابات العامل بـconditional updates؛ مهمة معادة تسترد run بheartbeat قديم، تتخطى candidates المنتهية، وتعيد تشغيل candidate مقاطع من الصفر بعد مسح fold rows الجزئية فلا تتكرر النتائج. إلغاء فعلي تعاوني بين candidates/folds وداخل SFS، وحالة/تقدم (`progress_percent`، وحدات، خطوة حالية، heartbeat، attempt_count) قابلة للاسترجاع. Idempotency عند الإنشاء بمفتاح صريح، وإعادة التشغيل لم benchmark queued/lease-stale تعيد الإرسال (مسار استرداد يدوي عند فشل dispatch ‏503).
5. **API** تحت `/api/feature-selection/benchmarks`: إنشاء 202 (تحقق ownership/session/archived وfingerprint وميزانيات قبل التنفيذ؛ fingerprint غير متاحة رفض صريح)، قائمة owner-scoped بلا fold rows، قراءة حالة/نتائج كاملة، إلغاء، وتحويل candidate مكتمل إلى توصية P2 **pending** عبر `.../candidates/{id}/adopt` مع benchmark id/fingerprints في `decision_inputs.provenance` (خطاف provenance جديد في خدمة التوصية لا يغيّر الإعداد المقترح ولا هوية freshness) — لا تنفيذ مباشر والاعتماد عبر موافقة P2، ومختبَر أن الموافقة تنجح بعد الاعتماد. إعادة الاعتماد idempotent ما دامت التوصية حية، وبعد رفض/انتهاء تُنشأ توصية جديدة. الـbaseline لا يُعتمد (422: لا إعداد لاعتماده). إعادة فحص fingerprint/config/policy قبل التنفيذ وقبل الاعتماد؛ أي تغير يجعل benchmark ‏`stale` صراحة (النتائج تبقى مقروءة، `adoption_eligible=false`) ويرفض الاعتماد.
6. **توثيق**: `docs/feature-selection-benchmarks.md` (عقد العدالة ودورة الحياة والميزانيات) وقسم benchmarks في `docs/API.md`. لا UI في P3 (P4 لاحقاً) ولم يُلمس frontend؛ Carbon & Citrus كما هي.

### ملفات

- Backend: `core/feature_selection_benchmark.py` (جديد)، `services/feature_selection_benchmark.py` (جديد)، `schemas/feature_selection_benchmark.py` (جديد)، `tasks/feature_selection_benchmark_tasks.py` (جديد)، `db/models.py`، migration `c4d8f2a61b93`، `api/routes/feature_selection.py`، `worker/worker.py`، `config/settings.py`، خطاف provenance في `services/feature_selection_recommendation.py`
- اختبارات: `backend/tests/test_feature_selection_benchmark_p3.py` (جديد، 27)
- Docs: `docs/feature-selection-benchmarks.md` (جديد)، `docs/API.md`، هذا السجل

### Migrations / API

- Migration واحدة جديدة `c4d8f2a61b93` كما أعلاه؛ لا تغيير في تاريخ مطبّق ولا حذف بيانات قائمة (إضافة جداول وunique constraint فقط).
- عقد API جديد كلياً تحت `/api/feature-selection/benchmarks` (إنشاء/قائمة/قراءة/إلغاء/اعتماد) بإصدار `melyron.feature_selection.benchmark.v1`؛ لا تغيير في عقود قائمة عدا إضافة provenance اختيارية داخل `decision_inputs` للتوصيات المعتمدة من benchmark.

### اختبارات

- مركّز P3: `pytest tests/test_feature_selection_benchmark_p3.py` = **27 passed / 0 failed / 0 skipped** (عدالة folds/scoring وتوقيعاتها، لا leakage بتسجيل صفوف fit المعالجة والـselector لكل fold، لا holdout، stability دقيقة، عزل أخطاء candidates، إلغاء محرك وخدمة، deadline، idempotency وdispatch recovery، ownership، quotas، حدود موارد SFS/RFE/صفوف/folds/candidates، chi2 للانحدار، الطرق التسع، stale قبل التنفيذ وقبل الاعتماد، اعتماد لتوصية pending مع provenance وموافقة P2 وإعادة اعتماد بعد رفض، استرداد عامل ميت دون تكرار، lease حي يمنع عاملاً ثانياً، migration disposable، Celery eager وتسجيل المهمة، API كامل، rate limit).
- Ruff: `python -m ruff check app tests` = **All checks passed**.
- Backend full suite: **1625 passed / 0 failed / 7 skipped** (كان 1598/7 قبل P3؛ الفرق 27 اختبار P3).
- Frontend: لم يُلمس، فلم تُشغَّل اختباراته.

### مخاطر

- PostgreSQL غير مشغَّلة لعدم توفر بيئة disposable هنا (موثق أعلاه)؛ الحماية تعتمد composite FKs وconditional updates وunique indexes، وDDL الـPostgreSQL مُولَّد offline بنجاح.
- النموذج الافتراضي عند عدم الاختيار هو أول candidate في قائمة النماذج الافتراضية؛ المقارنة عادلة لكن «الأفضل» مشروط بذلك النموذج، وهو مسجل في `model_name`/`model_selection_source`.
- ميزانية الوقت deadline تعاوني بين folds: fold واحد طويل (SFS كبير ضمن ميزانية fits) قد يتجاوزها قبل نقطة الفحص التالية؛ ميزانية fits تحدّ ذلك، وكل محاولة إعادة لها deadline جديد.
- تقدير العرض المحوَّل والذاكرة محافظ وقد يرفض/يحذّر قبل القياس الفعلي؛ candidate يتجاوز عرض 300 فعلياً يفشل معزولاً مع تحذير مسبق.
- لا سياسة retention لنتائج benchmark بعد (تتراكم حتى حذف الجلسة/المستخدم cascade)؛ قرار مؤجل كما في التدقيق.
- `Balanced_Accuracy` غير قابل للطلب كـ`cv_scoring` لأن عقد `ExecutionOptions` القائم لا يشمله (يُحسب ويُعرض ضمن metrics)؛ لم يُوسَّع العقد في P3.

### قبول P3

- Baseline + نفس CV folds/scoring لكل الطرق: **Passed** — توقيعات folds متطابقة مختبَرة، نموذج ومعالجة ثابتان.
- Stability وعدد ميزات ووقت: **Passed** — Jaccard/selection frequency وselected counts وruntime لكل candidate/fold محفوظة ومعروضة.
- Fingerprints وحفظ PostgreSQL: **Passed** ضمن حد البيئة — جداول ومigration وfingerprints dataset/config/benchmark؛ تشغيل PostgreSQL فعلي غير متاح هنا وموثق.
- Celery وإلغاء واسترجاع حالة: **Passed** — مهمة مسجلة، lease/heartbeat، إلغاء تعاوني، تقدم وحالة، استرداد دون تكرار.
- بلا holdout لاختيار الأفضل وبلا leakage: **Passed** — المحرك يستلم قسم التدريب فقط، والـfit داخل كل fold مختبَر بصفوف فعلية.
- نتائج محفوظة قابلة للاسترجاع بإعداداتها: **Passed** — config وإعدادات candidates وfold results محفوظة وتُقرأ عبر API.
- تحويل candidate لتوصية pending لا تنفيذ مباشر: **Passed** — provenance كاملة وموافقة P2 مطلوبة ومختبَرة.
- حدود موارد وquota وrate limit: **Passed** — رفض/تحذير صريح قبل الإدراج و429 عند تجاوز الحصة.

## P4 — Compare Methods UI

### موجود قبلاً

- Backend P3 كامل: إنشاء/قائمة/قراءة/إلغاء/اعتماد candidate كتوصية P2 pending، baseline خادمي، ميزانيات وقواعد stale/quota.
- واجهة Advanced يدوية بالطرق التسع ولوحة توصية P2 داخل قسم Feature selection، ومعاينة Datasets لست طرق (اتفاق selectors فقط، بلا أداء CV ولا حفظ ولا اعتماد).
- لا types/service/واجهة benchmark في frontend.

### نُفِّذ في هذه المرحلة

1. **Types وservice على عقد P3 الحقيقي** (`types/api.ts`، `feature-selection-benchmark-{api,state}.ts`): طلب/استجابة/list/adoption بإصدار `melyron.feature_selection.benchmark.v1`، إنشاء بـ`Idempotency-Key`، قائمة للاسترجاع، قراءة، إلغاء، اعتماد. بناء الطلب من خيارات Advanced مع إزالة selector اليدوي وopt-out ومرجع التوصية وtuning صراحة (مع تنبيهات ظاهرة)، وحظر أكثر من نموذج واحد لأن benchmark يثبّت النموذج. معالجة أخطاء برسائل واضحة: 422 ميزانية/توافق/تكرار، 429 quota/rate limit، stale، baseline/candidate غير قابل للاعتماد، 503 dispatch مع بقاء benchmark queued وقابلاً للاسترجاع، وأخطاء validation FastAPI.
2. **لوحة Compare methods داخل قسم Feature selection في Advanced** (بلا mode ثالث وبلا صفحة مستقلة وCarbon & Citrus كما هي): اختيار حتى 6 إعدادات من الطرق التسع مع إعدادات لكل طريقة عبر مكون حقول مشترك استُخرج من اليدوي (`feature-selection-draft-fields.tsx`) فلا تكرار، وvalidation اليدوي نفسه مع حساب ميزانية SFS بحدود P3 (per-fold مع retries + الإجمالي عبر folds، حظر فوق 20,000 وتحذير فوق النصف) وتقدير دورات RFE بمحاكاة الخادم (تحذير لأن الخادم يقدّر من العرض المحوَّل ويعيد الفحص 422)، وchi2 معطّلة للانحدار، وحد 300 عمود ميزات، وكشف التكرار. الـbaseline الخادمي مُعلن في العنوان والنص وجدول النتائج. إعدادات الطريقة اليدوية تزرع candidate طريقتها عند اختيارها، مع تنبيه أنها لا تدخل تلقائياً.
3. **تشغيل وحالة حية واسترجاع**: إنشاء 202 ثم polling كل ثانيتين أثناء queued/running/cancelling مع backoff عند أخطاء عابرة وسقف محاولات، شريط تقدم وخطوة حالية ووحدات folds وheartbeat ومحاولة، إلغاء من الواجهة (تعاوني خادمياً)، تحديث يدوي، واسترجاع آخر benchmark للجلسة عند إعادة التحميل عبر قائمة API ثم قراءة تفصيلية بـfold rows. فشل dispatch يعيد تحميل آخر benchmark حتى تبقى حالته وإلغاؤه متاحين.
4. **عرض النتائج الحقيقية**: جدول candidates مرتب بالـrank (DataTable القائم) يعرض الطريقة/الإعدادات، الحالة، metric الأساسي mean±std، stability (Jaccard)، عدد الميزات mean/min/max، runtime، وأخطاء candidate و`partial_success`، مع تفاصيل قابلة للطي لكل candidate: كل metrics بـmean/std وقيم folds، selection frequency، وfold rows. سياق مسجل: النموذج ومصدره (مختار/افتراضي خادمي)، folds/scoring، target/task، صفوف تدريب/holdout مع سياسة الحجز (`holdout_rows_used_for_selection=0`)، fingerprints مختصرة (dataset/config/benchmark ولكل candidate)، تقديرات موارد وحدود ميزانية وتحذيرات الخادم. Rank 1 مُعلن صراحة كمشروط بالنموذج/folds/scoring المسجلة لا «أفضل مطلق»، والفرق عن معاينة Datasets موضح في اللوحة (المعاينة بقيت كما هي).
5. **اعتماد للتدريب عبر P2 فقط**: زر اعتماد candidate المكتمل يحوّله إلى توصية pending تظهر في لوحة Advanced recommendation أسفل لوحة المقارنة، بحالتها وربط candidate بها (`recommendation_status`)، ولا تنفيذ مباشر. **فجوة عقد اكتُشفت وأُصلحت من جهة الواجهة**: توصية الاعتماد مربوطة خادمياً بسياق benchmark المحلول (target/task/preprocessing/النموذج/folds/scoring)، فالتدريب بخيارات مسودة تلقائية كان سيجعلها stale عند الحجز؛ لذلك تُفصح اللوحة عن سياق التدريب المقيّد قبل الموافقة، وبعد موافقة P2 يُرسل التشغيل التالي ذلك السياق الدقيق مع مرجع التوصية (تغيير إعدادات Advanced لا يغيّره، وفصل التوصية متاح). اختبار backend جديد يثبت الاعتماد→الموافقة→الحجز بسياق benchmark، وأن خيارات تلقائية تصبح stale بدل التدريب بسياق مختلف.
6. **لا تكرار**: حقول إعداد الطريقة مشتركة بين اليدوي وcandidates، وجدول/أزرار/حقول/حالات قائمة أُعيد استخدامها، وملخص إعدادات التوصية القائم يعرض إعدادات candidates، ولوحة P2 نفسها تستقبل التوصية المعتمدة بدل لوحة موازية.

### ملفات

- Frontend: `types/api.ts`، `feature-selection-benchmark-{api,state,panel}.ts(x)` و`feature-selection-draft-fields.tsx` جديدة، `analysis-studio-{state,settings}.ts(x)`، `feature-selection-recommendation-panel.tsx`، `agent-workspace-page.tsx`، `globals.css`
- اختبارات: `frontend/tests/feature-selection-benchmark-state.test.mjs` (جديد، 10)، اختبار عقد اعتماد/حجز في `backend/tests/test_feature_selection_benchmark_p3.py`
- Docs: قسم Compare Methods UI في `docs/feature-selection-benchmarks.md`، هذا السجل

### Migrations / API

- لا migrations ولا تغيير في عقود API: الواجهة تستهلك عقد P3 كما هو، واختبار backend يثبّت دلالة الاعتماد القائمة. لا خوارزميات جديدة ولا mock ولا mode ثالث ولا صفحة مستقلة.

### اختبارات

- Frontend node tests: `node --test tests/*.test.mjs` = **276 passed / 0 failed / 0 skipped** (كان 266؛ 10 جديدة: عقد الطلب وإزالة الحقول، validation اختيار الطرق/chi2/تكرار/حد candidates، ميزانيتا SFS/RFE، رسائل 422/429/stale/اعتماد، polling/إلغاء/قبول تحديثات/استرجاع، تحويل النتائج للعرض وpartial_success، سياق مشروط/holdout/حدود/تحذيرات، endpoints الخدمة وربط الاعتماد).
- Frontend lint (`eslint .`) وtypecheck (`tsc --noEmit`): ناجحان. Build (`next build` مع `NEXT_PUBLIC_API_BASE_URL` مضبوطاً): ناجح.
- Backend: لم يتغير كود إنتاجي؛ اختبار عقد جديد واحد (`test_adopted_recommendation_reserves_with_benchmark_context_options`). Ruff: **All checks passed**. Backend full suite: **1626 passed / 0 failed / 7 skipped** (كان 1625/7 قبل P4؛ الفرق اختبار العقد).

### مخاطر

- تقدير RFE في الواجهة من أعمدة المصدر بينما الخادم يقدّر من العرض المحوَّل؛ لذلك تحذير لا حظر، و422 الخادم حاسم ومعروض. تقدير SFS يستخدم folds المختارة أو 5 عند التلقائي (محافظ كما في اليدوي) وعدد أعمدة المصدر قبل حسم target تلقائي.
- آخر benchmark يُسترجع ويُعرض عند فتح الجلسة حتى لو قديم؛ حالته وتاريخ سياقه وfingerprints ظاهرة، وstale يمنع الاعتماد خادمياً وواجهةً.
- سياق التدريب المقيّد للاعتماد يعني أن تغيير إعدادات Advanced بعد الموافقة لا ينعكس على التشغيل المرتبط؛ مُفصح عنه قبل الموافقة وفصل التوصية متاح، وStandard AutoML لا يستخدم التوصيات كما في P2.
- لا اختبار متصفح حي في هذه المرحلة؛ التحقق باختبارات node للمنطق والعقد وبناء Next وlint/typecheck.

### قبول P4

- واجهة مقارنة داخل Advanced بلا mode ثالث/صفحة مستقلة: **Passed** — داخل قسم Feature selection القائم.
- تحديد طرق وتشغيل benchmark وعرض حالة: **Passed** — تسع طرق بإعداداتها، حد 6+baseline، polling/تقدم/إلغاء/استرجاع.
- مقارنة أداء/استقرار/وقت/عدد ميزات: **Passed** — CV mean/std وJaccard/runtime/selected counts وrank مشروط وأخطاء وpartial_success وholdout محجوز وfingerprints وحدود/تحذيرات.
- اختيار طريقة واعتمادها للتدريب: **Passed** — تحويل لتوصية P2 pending ثم موافقة صريحة، مع سياق تدريب benchmark مُفصح ومختبَر حجزاً.
- بيانات benchmark حقيقية لا mock: **Passed** — عقد P3 فقط، ومعاينة Datasets مميزة صراحة وبقيت كما هي.
- هوية Carbon & Citrus: **Passed** — متغيرات ومكونات قائمة فقط.

## P5 — Reports and Notebook Reproducibility

### موجود قبلاً

- ملخص FS غني في السجل (طريقة/configuration/selected/excluded مع source/score/rank/reason/mapping، وSFS بـselection_order دون ranking)، وسجل تنفيذ Auto/التوصية (policy/attempts/fallback/fingerprint)، وshadow وopt-out، وprovenance benchmark داخل `decision_inputs` للتوصية المعتمدة.
- `feature_selection_execution` يصل snapshot وحمولة التقرير القياسية منذ P1، لكن قالب التقرير المُشرَف صامت عن FS، وحمولة executor تُسقط execution/shadow، وbenchmark provenance لا يصل سجل التنفيذ أصلاً.
- النوت بوك المُشرَف markdown بالطريقة والعددين مع تصريح بعدم إعادة تركيب selector، وpreprocessing hardcoded، وsplit ثابت 20%/42، ونموذج fallback صامت إلى Logistic/Linear. نوت بوك targetless قوي canonical (بقي كما هو).
- تلوث عبر runs: operations كل الجلسة، وEDA/profile/figures أحدث حالة جلسة، و`registry_info` أول نسخة لا نسخة run. Registry يعرض FS كـJSON خام يقتطعه budget `_safe_json` بصمت ويسقط shadow، وPlayground بلا تمييز مختار/مستبعد.

### نُفِّذ في هذه المرحلة

1. **قسم Feature Selection كامل في التقرير المُشرَف** (`core/report_generator.py`): تطبيع منظم من Resolved Configuration المحفوظة مع Training Run فقط (ملخص fitted + سجل تنفيذ + إعداد محلول محفوظ + shadow)، لا إعدادات واجهة حالية. يعرض: الحالة (مطبّق/baseline/opt-out/shadow/غير مسجل بصدق)، الطريقة الفعلية، source (يدوي/Simple Auto/توصية Advanced معتمدة)، decision reason وقاعدة ونسخة السياسة، recommendation id، خطة fallback وجدول المحاولات كاملاً (طريقة/configuration/حالة/مرحلة وفئة فشل/final effective)، parameters المحلولة وconfiguration المُركَّبة، fit partition/rows وأعداد الميزات، selected/excluded مع source_feature وrank/score فقط عندما صالحة ومتاحة، SFS بـselection_order دون أي ranking مختلق، خريطة original-to-transformed مع dropped/uncertainties أو إعلان عدم توفرها، dataset fingerprint كاملاً أو سبب عدم توفره، وbenchmark provenance (benchmark/candidate id وfingerprints وrank/metric/stability/runtime) عند اعتماد benchmark. كل اقتطاع (مسجل عند الحفظ أو عند العرض بحد 100 صف) مُعلن صراحة بعدّاداته. القسم داخل outline/Contents وCarbon & Citrus كما هي.
2. **تمرير provenance كاملاً**: benchmark provenance تنتقل من `decision_inputs` عبر `ReservedRecommendation.execution_plan` إلى سجل الـrun قبل التدريب (`feature_selection_recommendation_execution.benchmark_provenance`) وسجل التنفيذ، ومنه إلى التقرير والـnotebook وRegistry. snapshot التقرير يحفظ الآن `feature_selection_shadow` و`feature_selection_config` (إعداد المحاولة الفعّالة الفعلي أو اليدوي، وNone عند baseline) و`target_column` صريحاً وEDA summary/profile/operations الملتقطة وقت التدريب. حمولتا executor وstandard تمرّران execution/shadow/config بدل إسقاطها، وexecutor يملأ الناقص فقط من سجلات الـrun نفسه (config_json policy records ونسخة Registry الخاصة بالـrun) لتشغيلات أقدم من snapshot الجديد.
3. **Run-scoping**: عند وجود snapshot للـrun تُستخدم figures/EDA/profile/operations منه فقط، ونسخة Registry هي نسخة الـrun (مطابقة `experiment.run_id`) لا الأولى، والهدف/المهمة لا يُستعاران من جلسة لاحقة. العمليات الجديدة موسومة بـ`run_id` في details (preprocessing وEDA القياسية) فتُصفّى للـrun حتى بلا snapshot operations. تشغيل قديم بلا snapshot وحالته ليست الأحدث: لا قيم من run لاحق إطلاقاً (نطاق unavailable مُعلن في التقرير). حالة legacy مطابقة للـrun بلا snapshot تبقي ملفات الجلسة موسومة صراحة «latest session state» في قسمي العمليات وEDA. **ما يبقى**: وصف dataset (rows/columns) من ملف الجلسة الحالي لأن dataset الجلسة واحد؛ وEDA figures للتشغيلات الجديدة غير ملتقطة في snapshot (تظهر figures التدريب فقط، وEDA summary/profile من وقت التدريب)؛ وتقارير Standard تُعيد توليد EDA من إعدادات الـrun نفسه وقت الإنشاء.
4. **Notebook يعيد الإنتاج فعلياً** (`core/code_generator.py`، بنمط targetless Melyron-backed): يضمّن الإعدادات المحلولة المحفوظة (preprocessing_config، selector بطريقته وparameters، split المسجل test_size/random_state وطريقته بما فيها inference-probe للمهام auto، training controls، tuning params) ويعيد التركيب عبر مسارات الإنتاج نفسها (`load_from_bytes`، `prepare_xy_for_training`، `build_preprocessor`، `build_training_pipeline`، `split_training_data`) بلا preprocessing hardcoded وبلا نسخ منطق selector. يعرض policy version والمحاولات/fallback وbenchmark provenance وshadow/opt-out في markdown، ويتحقق أن selected features وSFS selection_order المعاد تركيبها تطابق المسجل (خطأ صريح عند الاختلاف)، ويعرض mapping. نموذج غير معروف أو preprocessing/split غير محفوظ أو selector مطبّق بلا إعداد محلول محفوظ = خطأ صريح بلا أي fallback صامت؛ executor يسجل `notebook_error` ويبقي التقرير صالحاً. مساعدات عامة جديدة في trainer (`build_training_pipeline`/`split_training_data`/`split_training_data_after_inference`/`feature_selection_summary`/`apply_training_class_weights`) و`evaluation.split_method` مسجل. **مقايضة صريحة**: لم يعد notebook المُشرَف portable/Colab؛ يتطلب checkout backend مثل targetless، لأن إعادة إنتاج selector تسع طرق وpreprocessor الذكي بلا نسخ كود الإنتاج مستحيلة بصدق.
5. **Registry/Playground**: إسقاط FS منظم محدود في Registry (ملخص fitted مع selected/excluded/selection_order/mapping وعدّادات اقتطاع صريحة، shadow projection، benchmark provenance في execution projection) بدل JSON خام مقتطع بصمت. صفحة تفاصيل النسخة تعرض بطاقة Feature Selection منظمة (حالة/source/policy/fallback/attempts/parameters/selected/excluded/mapping/shadow/benchmark) وتستبعد مفاتيح FS من جداول JSON العامة. Playground يميّز الحقول الأصلية Selected/Partially selected/Excluded by feature selection من السجل، مع إعلان الاقتطاع، وتبقى الأعمدة المستبعدة مطلوبة من schema وتُحذف داخل pipeline المُركَّبة.

### ملفات

- Backend: `core/{report_generator,code_generator,trainer}.py`، `services/{core_execution_service,report_training_state,standard_report_service,feature_selection_recommendation,model_registry}.py`، `agents/pipeline_agent/executor.py`، `tasks/standard_tasks.py`
- Frontend: `features/models/feature-selection-registry-state.ts` (جديد)، `model-version-detail-page.tsx`، `model-playground-page.tsx`
- اختبارات: `backend/tests/test_feature_selection_p5.py` (جديد، 13)، تحديث اختباري notebook في `test_trainer.py` و`test_model_catalog.py`، `frontend/tests/feature-selection-registry-state.test.mjs` (جديد، 5)
- Docs: `docs/API.md` (دلالة notebook المُشرَف)، هذا السجل

### Migrations / API

- لا migrations: الحفظ في snapshot ملفي وأعمدة JSON قائمة؛ `evaluation.split_method` و`benchmark_provenance` إضافات JSON.
- عقود API: لا حذف ولا تغيير دلالة؛ إضافات داخل `metrics`/`training_configuration` في Registry (إسقاط FS منظم بدل خام، ومفتاح shadow، وbenchmark provenance داخل execution). سلوك notebook تغيّر مقصوداً: Melyron-backed من إعدادات مسجلة، وغيابه عند عدم اكتمال السجل بدل fallback صامت.

### اختبارات

- مركّز P5 backend: `pytest tests/test_feature_selection_p5.py` = **13 passed / 0 failed / 0 skipped** (محتوى تقرير يدوي/Auto+fallback+benchmark/opt-out/baseline+shadow/SFS بلا ranking/اقتطاع صريح/غير مسجل، عدم اختلاف التقرير عن سجل التنفيذ، snapshot roundtrip، حمولة standard، provenance إلى execution plan، إسقاطات Registry، notebook يعيد التركيب بتنفيذ خلاياه على CSV اصطناعي ومطابقة selected/mapping، أخطاء صريحة بلا fallback، opt-out notebook، وrun-scoping في executor ضد حالة جلسة لاحقة).
- مركّز موسّع (P5 + تقارير + registry + P1 + P2): **99 passed / 0 failed / 2 skipped**.
- Ruff: `python -m ruff check app tests` = **All checks passed**.
- Backend full suite: **1639 passed / 0 failed / 7 skipped** (كان 1626/7 قبل P5؛ الفرق 13 اختبار P5).
- Frontend node tests: `node --test tests/*.test.mjs` = **281 passed / 0 failed / 0 skipped** (كان 276؛ 5 جديدة).
- Frontend lint وtypecheck: ناجحان. Build (`next build` مع `NEXT_PUBLIC_API_BASE_URL`): ناجح.

### مخاطر

- notebook المُشرَف لم يعد portable: يتطلب بيئة Melyron backend والملف الأصلي؛ تشغيلات قديمة بلا preprocessing_config/split/إعداد selector محفوظ لن تحصل على notebook (خطأ صريح مسجل) بدل notebook مضلّل.
- snapshot يكبر (EDA summary/profile/operations + shadow/config)؛ محدود بملخصات لا بيانات صفوف، وfigures التدريب كانت محفوظة أصلاً.
- عرض selected/excluded/mapping في التقرير وRegistry محدود بـ100 صف مع إعلان صريح؛ السجل الكامل يبقى في ملخص الـrun وartifact.
- EDA figures غير ملتقطة per-run بعد؛ تقارير runs جديدة تعرض figures التدريب وملخص EDA وقت التدريب، والقديمة بلا snapshot تُوسم latest-session أو unavailable بدل التلوث الصامت.
- إعادة تركيب notebook تعتمد تطابق إصدارات المكتبات والبيانات؛ اختلاف selected يُرفع خطأ صريحاً في خلية التحقق بدل إخفائه.

### قبول P5

- التقرير يسجل الطريقة الفعلية وparameters: **Passed** — محلولة وم fitted، من سجل الـrun.
- source/reason/policy version/fallback: **Passed** — مع جدول محاولات وخطة fallback وحالات shadow/opt-out/baseline.
- selected/excluded/ranking صالح/mapping: **Passed** — rank/score عند التوفر فقط، SFS selection_order، mapping أو إعلان غيابه، اقتطاع معلن.
- benchmark id/fingerprint: **Passed** — provenance تصل التنفيذ والتقرير والـnotebook وRegistry.
- مصدره resolved config محفوظة مع run: **Passed** ضمن حدود موثقة — snapshot/run records فقط، ونطاقات EDA/operations/registry موسومة بصدق عند تعذر الـrun-scoping الكامل لتشغيلات قديمة.
- Notebook يعيد preprocessing+FS من run: **Passed** — مسارات إنتاج نفسها، split مسجل، تحقق selected/order، تنفيذ خلايا مختبَر.
- أي fallback ظاهر بوضوح: **Passed** — في التقرير والـnotebook وRegistry/Playground، وبلا نموذج/preprocessing fallback صامت.

## P6 — Unsupervised Feature Selection Polish

### موجود قبلاً

- Backend targetless يدعم طريقتين فقط (`variance_filter`/`correlation_filter`) بعقد صارم (`TargetlessFeatureSelectionConfig`)، و`TargetlessFeatureSelector` يرفض `y` والطرق السبع supervised، وcomposite يطبّق FS مرة واحدة قبل DR.
- فجوات التدقيق: لا UI/builders ترسل `feature_selection`، و`TargetlessCompositionOptions` في frontend ينقصه الحقل، وأدوات Agent targetless بلا وسيط FS، و`session.target_column` المخزّن قد يتسرب عند `feature_columns=None`/`"all"`، وفشل selector يُفشل التشغيل بلا fallback أو تحقق مسبق، وتتبع غير موحّد (composite بلا report/notebook/provenance FS)، ولا scores محفوظة ولا عدّادات اقتطاع صريحة ولا original-feature mapping موحّدة، ولا تحذير دلالة threshold مع scaling/one-hot، واختبارات targetless FS شبه رمزية.

### نُفِّذ في هذه المرحلة

1. **UI/builders/types (المهام الأربع)**: حالة FS مشتركة جديدة (`analysis-studio-targetless-feature-selection-state.ts`) بنوع لا يمثّل إلا الطريقتين label-free، وvalidation runtime يرفض الطرق السبع supervised وأي extra keys وحدود threshold/top_k/min_features. مكوّن `TargetlessFeatureSelectionFields` داخل `analysis-studio-settings.tsx` (Toggle/SelectField/TextInput والكلاسات القائمة، Carbon & Citrus كما هي): تفعيل، طريقة (Variance/Correlation فقط — supervised غير معروضة أصلاً)، threshold مع hint حسب الطريقة وscaling، top_k اختياري، min_features، وشرح one-hot وfallback المسجّل. draft مستقل لكل workflow (clustering/anomaly/DR/composite)، وdraft غير صالح يمنع بدء الطلب. الـbuilders الأربعة تقبل وسيط FS اختيارياً أخيراً، ترسل `feature_selection` فعلياً عند التفعيل وتحذفه عند التعطيل، وتعيد `null` للطلب كله عند config غير صالح بدل إرساله. types مزامنة: `TargetlessCompositionOptions.feature_selection` و`TargetlessFeatureSelectionTracking` كامل و`CompositionProvenance.feature_selection`. عمود الهدف المخزّن في الجلسة مستبعد من defaults وselect-all في الواجهة وcheckbox الخاص به معطّل موسوم «stored target — excluded».
2. **أدوات Agent targetless**: وسيط `feature_selection` بعقد صارم (`additionalProperties=False`، enum بطريقتين فقط، خصائص method/threshold/top_k/min_features فقط) في `run_clustering` و`run_anomaly_detection` و`run_dimensionality_reduction` و`propose_dimensionality_reduction_plan` و`propose_composition_plan`، مع تحقق صريح عبر `TargetlessFeatureSelectionConfig.model_validate` في `validate_tool_arguments` يرفض supervised السبع وextra keys وthreshold خارج نطاق الطريقة وbool-as-number و`min_features > top_k`. الـexecutor يمرّر FS والهدف المخزّن، ونتائج clustering/anomaly تعرض tracking.
3. **منع تسرب target**: حقل server-recorded جديد `excluded_session_target_column` في canonical configuration (execution وcomposition) لا يرسله العملاء عبر options. `validate_targetless_execution_configuration` يقبل `stored_target_column` ويستبعد الهدف المخزّن عند `feature_columns=None` وعند `"all"` وعند قائمة صريحة تحتويه، ويسجّله؛ وإن لم تبقَ ميزة مؤهلة يُرفض صراحة قبل التنفيذ. `exclude_stored_target_from_composition` للـcomposite. موصّل في routes وخدمات التنفيذ وAgent executor وتحضير الميزات كدفاع إضافي، والاستبعاد وسببه (منع label leakage) في النتيجة والtracking والتحذيرات.
4. **تحقق مسبق وfallback مسجّل**: `prepare_targetless_features` يلائم preprocessor أولاً لقياس العرض المحوَّل الدقيق ثم يتحقق من selector قبل fit الـestimator. `min_features` أكبر من العرض المحوَّل = رفض صريح قبل التنفيذ (حتى baseline لا يحققه). تجاوز `correlation_filter` حد 300 ميزة مسجَّلة، أو احتفاظ selector بأقل من `min_features`/صفر = fallback مسجّل إلى baseline دون FS (`status="fallback_baseline"`، `fallback.applied/policy/reason`، تحذير واضح، ولا خطوة `feature_selection` في الـpipeline). إن كان baseline نفسه غير آمن (estimator لا يدعم sparse وحد dense أقل من العرض) = رفض صريح قبل التنفيذ مع ذكر سبب فشل selector وحد الـestimator. لا فشل صامت ولا مرور صامت في أي مسار.
5. **تتبع موحّد**: `feature_selection_tracking` (schema_version=1) في نتيجة التحضير: status (`not_configured`/`applied`/`fallback_baseline`)، config وeffective_config، fallback، الهدف المستبعد وسببه، عدّادات input→transformed→selected/dropped، `score_kind="variance"` (scores حقيقية من `scores_` في selector — variance هي score لـvariance_filter وranking score لـcorrelation_filter، بلا خوارزمية جديدة)، selected/dropped preview بحد 100 مع `*_truncated_count` صريح وكل عنصر بـname/original_feature/score/reason، وoriginal-feature mapping preview بحد 100 مع total/truncated counts (يزيل prefixes ويعالج date expansion وone-hot suffix بأطول مصدر مطابق، ويعيد `None` بدل التخمين عند الغموض)، وتحذيرات دلالة: threshold variance بعد scaling أو بوحدات خام حساسة للمقاييس، وranking correlation يعتمد scaling، والاختيار على أبعاد one-hot قد يحذف فئات نادرة مستقلاً عن العمود المصدر. موصّل إلى `execution_metadata.feature_selection` و`targetless_metadata` وDR manifest وartifact metadata و`CompositionProvenance.feature_selection` (حقل اختياري متوافق مع provenance قديمة) وmetadata تقارير/notebooks المهام الأربع.
6. **تقارير وnotebooks للمهام الأربع بما فيها composite**: macro موحّد `targetless_feature_selection` في تقارير clustering/anomaly/DR/composite يعرض status والطريقة والparameters وfallback وسببه والهدف المستبعد وعدّادات وscore kind وselected/dropped/mapping حتى 30 مع إعلان صريح بعدد الباقي وتحذيرات scaling/one-hot وتنبيه أن supervised غير قابلة للتنفيذ unsupervised. composite حصل على report وnotebook جديدين (`generate_composition_report`/`generate_composition_notebook`/`register_composition_deliverables`): يعيدان resolve والتحقق من عدم تسرب الهدف والتحضير المشترك مع FS/fallback وrow scope/mapping hash وtracking ثم DR وclustering وتصدير الصفوف؛ فشل توليدهما تحذير مسجّل لا يُفشل النتيجة المُركَّبة، وملفاتهما تُتتبَّع للـrollback. notebooks المهام المفردة تحمل خلايا FS تتحقق من status وselected names وfallback مقابل المسجّل.
7. **إصلاحات ضمن النطاق**: عدم رفض عرض dense قبل selector عندما يكون FS مهيّأً وقد يقلّل العرض (الفحوص الدقيقة بعد الاختيار ورفض fallback غير الآمن باقية)، وloader اختبار composite frontend يقبل imports بامتداد `.ts` صريح (`allowImportingTsExtensions`)، وتحديث اختباري composition قائمين ليعكسا report/notebook الجديدين (6 artifacts بدل 4، وربط history بالـdeliverables الحقيقية بدل dummy).

### ملفات

- Backend: `schemas/{execution_configuration,targetless_composition}.py`، `core/{feature_selection,report_generator,code_generator}.py`، `services/{execution_configuration,targetless_preparation,targetless_execution_service,targetless_composition_execution,targetless_report_service}.py`، `api/routes/runs.py`، `agents/pipeline_agent/{tools,executor}.py`
- Frontend: `types/api.ts`، `features/agent-workspace/analysis-studio-targetless-feature-selection-state.ts` (جديد)، builders الأربعة، `analysis-studio-settings.tsx`، `tsconfig.json`
- اختبارات: `backend/tests/test_feature_selection_p6.py` (جديد، 30)، `frontend/tests/targetless-feature-selection-state.test.mjs` (جديد، 5)، تحديث `test_composition_agent_history.py` و`test_targetless_composition_execution.py` و`composite-workflow.test.mjs`
- Docs: هذا السجل

### Migrations / API

- لا migrations: الحقول الجديدة في JSON/config/provenance/artifact metadata القائمة.
- عقود API إضافية متوافقة رجعياً: `feature_selection` في composite options (كان مدعوماً backend وأصبح مرسلاً من frontend)، وحقل canonical server-recorded `excluded_session_target_column` (لا يرسله العملاء)، وtracking في execution metadata و`CompositionProvenance.feature_selection` الاختياري. لا حذف ولا تغيير دلالة قائمة، ولا خوارزميات جديدة، ولا mock.

### اختبارات

- مركّز P6 backend: `pytest tests/test_feature_selection_p6.py` = **30 passed / 0 failed / 0 skipped** (رفض supervised السبع في config/options/composition/selector، حدود config وselector وحتمية وscores، leakage عند None/"all"/قائمة صريحة/composite، fallback للbaseline ورفض صريح عند min_features غير القابل وbaseline غير الآمن، اقتطاع 150→100 بعدّادات، عقد أدوات Agent الخمس، تنفيذ حقيقي clustering/anomaly/DR/composite مع FS وهدف مخزّن والتحقق من tracking/report/notebook/artifact metadata/provenance، وتنفيذ fallback ظاهر في النتيجة والتقرير).
- مركّز targetless قائم: preparation + execution configuration + composition contract = **60 passed / 0 failed**.
- Ruff: `python -m ruff check app tests` = **All checks passed**.
- Backend full suite: **1669 passed / 0 failed / 7 skipped** (كان 1639/7 قبل P6؛ الفرق 30 اختبار P6). أول تشغيل كامل 1666/3/7: فشلان من أثر P6 المقصود (عدد artifacts وربط history بعد report/notebook composite) أُصلحا في الاختبارين وأُعيد التشغيل كاملاً، وفشل ثالث متقطع سابق خارج النطاق في `test_google_oauth` (توقيع state: قلب آخر حرف base64 قد لا يغيّر البايتات) نجح عند إعادة تشغيله منفرداً 3 مرات ولا ملفات auth تغيّرت في P6.
- Frontend node tests: `node --test tests/*.test.mjs` = **286 passed / 0 failed / 0 skipped** (كان 281؛ 5 جديدة للـbuilders/types/validation).
- Frontend lint (`eslint .`) وtypecheck (`tsc --noEmit`): ناجحان. Build (`next build` مع `NEXT_PUBLIC_API_BASE_URL` مضبوطاً كما يتطلب الإنتاج): ناجح؛ بدونه يفشل prerender كما قبل هذه المرحلة (متطلب بيئة قائم).

### مخاطر

- fallback إلى baseline يغيّر دلالة النتيجة مقارنة بطلب المستخدم؛ مسجّل وظاهر في النتيجة والتقرير والnotebook، ولا سياسة auto targetless جديدة تُخترع.
- variance/correlation على أبعاد prepared/one-hot قد يحذف إشارة نادرة مهمة خصوصاً في anomaly؛ التحذير ظاهر لكن القرار للمستخدم.
- threshold variance حسّاس لـscaling (بعد scaling أو وحدات خام)؛ موثّق في UI والتقرير لكنه يبقى مصدر سوء ضبط.
- previews التتبع محدودة بـ100 والتقرير يعرض 30؛ العدّادات صريحة لكن القوائم الكاملة ليست في كل سطح.
- original-feature mapping heuristic على أسماء محوّلة؛ يعيد `None` في الحالات الغامضة بدل التخمين.
- report/notebook composite جديدان؛ فشل توليدهما تحذير مسجّل ولا يُفشل fitted artifacts.
- لا benchmark/stability ولا توصية auto للـtargetless؛ خارج نطاق P6 كما نُفِّذ.
- إعادة إنتاج notebook تعتمد على dataset وإصدارات مكتبات متوافقة وrow mapping.

### قبول P6

- UI/builders للمهام الأربع ترسل `feature_selection` فعلياً وtypes مزامنة: **Passed** — clustering/anomaly/DR/composite، وsupervised غير معروضة وغير قابلة للتمثيل في النوع ولا التنفيذ.
- أدوات Agent targetless تقبل FS بعقد صارم: **Passed** — خمس أدوات، enum بطريقتين، رفض supervised/extra keys مختبَر.
- منع تسرب `session.target_column` عند None/"all"/قائمة صريحة مع تسجيل السبب: **Passed** — كل مسارات targetless بما فيها composite، واختبارات leakage.
- فشل selector لا يُفشل بصمت ولا يمر بصمت: **Passed** — تحقق مسبق، fallback baseline مسجّل وظاهر، أو رفض صريح قبل التنفيذ عند عدم سلامة baseline/min_features.
- تتبع موحّد config/selected/dropped/reasons/scores/mapping/عدّادات اقتطاع في metadata/provenance/report/notebook للمهام الأربع: **Passed** — بما فيها composite report/notebook الجديدان، وتحذيرات scaling/one-hot.
- اختبارات per-task ورفض supervised السبع وحدود/leakage/fallback/حتمية/frontend builders: **Passed** — 30 backend + 5 frontend جديدة، وfull suites خضراء.

## خاتمة البرنامج — Feature Selection P0–P6

| المرحلة | النطاق | Backend full | Frontend | قبول |
|---|---|---|---|---|
| P0 Shadow | تفعيل Shadow إنتاجياً، حفظ قرار/fingerprint/mapping، إزالة حقول ميتة | 1565 passed / 7 skipped | لم يُلمس | Passed |
| P1 Simple Auto | opt-out عربي/إنجليزي، حفظ resolved config قبل التنفيذ، projection وواجهة | 1583 passed / 7 skipped | 260 passed | Passed |
| P2 Advanced Recommendation | واجهة توصية، fallback chain منفذة، reserved/release، migration `b7c2e91a4f08`، concurrency | 1598 passed / 7 skipped | 266 passed | Passed |
| P3 Benchmark Backend | محرك CV عادل + baseline، جداول/migration `c4d8f2a61b93`، Celery/lease/إلغاء، اعتماد لتوصية pending | 1625 passed / 7 skipped | لم يُلمس | Passed ضمن حد بيئة PostgreSQL |
| P4 Compare UI | لوحة مقارنة داخل Advanced، polling/إلغاء/استرجاع، اعتماد عبر P2 بسياق benchmark | 1626 passed / 7 skipped | 276 passed | Passed |
| P5 Reports/Notebook | قسم FS كامل في التقرير، provenance كاملة، notebook يعيد الإنتاج، Registry/Playground | 1639 passed / 7 skipped | 281 passed | Passed |
| P6 Unsupervised Polish | UI/builders/Agent للtargetless، leakage guard، fallback مسجّل، تتبع موحّد، composite report/notebook | 1669 passed / 7 skipped | 286 passed | Passed |

قبول كل مرحلة مفصّل في قسمها أعلاه؛ كلها **Passed** ضمن الحدود الموثقة صراحة في كل قسم (أبرزها: سباقات/migration PostgreSQL غير مشغَّلة لعدم توفر بيئة disposable في P2/P3، وnotebook المُشرَف Melyron-backed غير portable منذ P5).

### مخاطر متبقية عامة

- PostgreSQL فعلياً غير مختبَر في بيئة التنفيذ (P2 concurrency وP3 migration): الحماية تعتمد conditional updates وunique/composite FKs وDDL مُولَّد offline؛ يلزم تشغيل على PostgreSQL disposable قبل الاعتماد الإنتاجي.
- تكلفة fallback: كل محاولة بديلة تعيد التدريب كاملاً (حتى ~4× في Auto/التوصية) — مقصود ومسجّل ومعلن قبل الموافقة، لكنه يستهلك موارد.
- سجلات JSON تكبر (mapping كاملة، execution، snapshot، tracking previews)؛ محدودة بسقوف وعدّادات اقتطاع صريحة لكن بلا سياسة retention لنتائج benchmark بعد.
- كشف opt-out regex قد يفوّت صيغاً غير مغطاة؛ مفتاح الواجهة مسار مضمون والأثر محافظ ومسجّل.
- لوحة التوصية لا تستعيد توصية سابقة بعد إعادة تحميل الصفحة (لا list endpoint)؛ تنتهي بـTTL ساعتين.
- notebook (مُشرَف وtargetless) يتطلب بيئة Melyron backend والملف الأصلي وإصدارات مكتبات متوافقة؛ اختلاف الإصدارات يُرفع خطأ صريحاً في التحقق بدل إخفائه.
- دلالات targetless (scaling/one-hot/fallback baseline) موثقة ومحذَّرة لكنها تبقى قرارات مستخدم قد تحذف إشارة نادرة.
- فشل متقطع سابق خارج النطاق في اختبار Google OAuth state (قلب آخر حرف base64) ظهر مرة في أول تشغيل كامل لـP6 ونجح منفرداً؛ يستحق إصلاحاً مستقلاً خارج برنامج Feature Selection.
- لا push/merge تم في البرنامج كله؛ الفرع `feature/feature-selection-roadmap` محلي بانتظار موافقة المستخدم للنشر ومراجعة PR وCI.
