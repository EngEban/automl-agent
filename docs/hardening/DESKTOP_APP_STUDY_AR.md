# دراسة: تحويل Melyron إلى تطبيق Desktop يُنزَّل من GitHub Releases

> دراسة فقط (2026-12-25)، لم يُنفَّذ التحويل. الهدف: تثبيت محلي Windows/macOS/Linux، عمل offline قدر الإمكان، دون كسر نسخة الويب.

## الخيارات الواقعية
| الخيار | الفكرة | الحجم التقريبي | المزايا | العيوب |
|---|---|---|---|---|
| **Tauri 2 + sidecar Python** | واجهة Next.js في WebView نظامي، وBackend FastAPI مجمّد (PyInstaller) كعملية جانبية | 80–250MB مع مكتبات ML | خفيف، تحديثات مدمجة، أمان صلاحيات | تجميد sklearn/pandas صعب، اختلاف WebView بين الأنظمة |
| **Electron + sidecar Python** | Chromium مضمّن + نفس sidecar | 250–500MB | اتساق واجهة، منظومة ناضجة | حجم/ذاكرة أكبر، سطح هجوم أوسع |
| **مثبّت خدمات محلي** | حزمة تثبّت Docker/خدمات وتفتح المتصفح | متغير | أقل تغيير كود | تجربة غير «تطبيق»، اعتماد Docker عند المستخدم |
| **PWA/ويب فقط** | لا تنزيل حقيقي | — | صفر صيانة إضافية | لا offline حقيقي ولا ملفات محلية عميقة |

## المعمارية المقترحة (Tauri)
- **Frontend:** بناء Next.js static export داخل Tauri؛ استبدال أي SSR/API routes بطلبات إلى sidecar على `127.0.0.1` بمنفذ عشوائي وtoken جلسة محلي لكل تشغيل.
- **Backend:** FastAPI مجمّد PyInstaller (onedir لا onefile لسرعة بدء وفحص antivirus)، يُشغَّل/يُوقف مع التطبيق، وhealth check قبل فتح الواجهة.
- **قاعدة البيانات:** SQLite محلية (WAL) بدل PostgreSQL؛ يتطلب تدقيق migrations وJSON وconcurrency، أو PostgreSQL مضمّن (أثقل وأعقد). SQLite هو الخيار العملي لفرد واحد.
- **Redis/Celery:** استبدالهما بوضع محلي: تنفيذ مهام في عملية worker محلية/threads مع قائمة SQLite، وleases بملف/DB بدل Redis. يلزم تجريد queue خلف واجهة واحدة للويب والDesktop.
- **التخزين:** مجلد بيانات نظامي (AppData/Application Support/XDG) للdatasets/artifacts/logs، مع نسخ احتياطي/تصدير واستيراد مشروع.
- **المصادقة:** وضع محلي أحادي المستخدم افتراضياً (بلا تسجيل)، مع قفل اختياري بكلمة مرور؛ حسابات الويب/Google OAuth تصبح مزامنة اختيارية لاحقاً لا شرطاً.
- **مزودو LLM:** مفاتيح المستخدم في keychain نظام التشغيل (لا ملف نصي)، Ollama المحلي يصبح ميزة طبيعية، والعمل offline كامل للتدريب المحلي؛ مزودو السحابة عند الاتصال فقط وبموافقة إرسال كما الآن.
- **Artifacts/الأسرار:** مفتاح توقيع HMAC يُولَّد محلياً ويُحفظ في keychain؛ legacy unsigned يُعاد تصديره محلياً.
- **التحديثات والتوقيع:** Tauri updater موقّع، GitHub Releases بقنوات stable/beta وchecksums؛ Windows يحتاج شهادة code signing لتقليل SmartScreen، وmacOS يحتاج Apple Developer + notarization (كلفة سنوية)، وLinux AppImage/deb.

## تجربة التثبيت والأداء
- Windows: MSI/NSIS، macOS: DMG موقّع وموثّق، Linux: AppImage + deb. أول تشغيل: معالج قصير (مجلد بيانات، مزود LLM اختياري، dataset تجريبي).
- الحجم يقوده Python+sklearn/pandas/scipy لا الغلاف؛ توقّع 200–450MB مثبّتاً. الأداء: تدريب محلي بسرعة الجهاز، بدء أبطأ من الويب بسبب sidecar، ذاكرة Electron أعلى من Tauri بوضوح.

## المخاطر
1. تجميد مكتبات ML وbinaries عبر 3 أنظمة ومعماريات (x64/ARM) — أكبر جهد صيانة، وCI مصفوفة كاملة.
2. انحراف سلوك SQLite عن PostgreSQL وغياب Redis/Celery قد يخلق مسارين للاختبار.
3. توقيع/notarization وantivirus false positives وكلفة شهادات.
4. دعم مستخدمين على أجهزة ضعيفة وبيانات محلية بلا نسخ احتياطي تلقائي.
5. تحديثات تكسر DB محلية إن غاب migration/rollback مجرّب.

## خطة انتقال مرحلية وrollback
1. **تجريد:** واجهات queue/storage/auth-mode دون تغيير سلوك الويب + اختبارات. 2. **نموذج أولي:** Tauri + sidecar + SQLite لرحلة upload→train→predict على Windows فقط. 3. **تغليف:** مثبّتات وتوقيع وتحديثات وGitHub Releases beta. 4. **توسع:** macOS/Linux ومزامنة اختيارية. كل مرحلة فرع/PR مستقل؛ rollback = إبقاء نسخة الويب هي الرسمية وإيقاف قناة Desktop دون مساس ببيانات الويب، وتصدير مشروع Desktop كحزمة قابلة للاستيراد.

## التوصية الصريحة
ابدأ بـ**Tauri + sidecar** كنموذج أولي بعد إغلاق بوابات Beta للويب، لا قبلها. الجهد الواقعي: نموذج أولي أسابيع، منتج موقّع متعدد الأنظمة أشهر وصيانة مستمرة. القيمة الحقيقية: خصوصية وoffline وبيانات لا تغادر الجهاز — وهي ميزة تنافسية قوية لـMelyron إن ثبت طلبها من مستخدمي Beta.
