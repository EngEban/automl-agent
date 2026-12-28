// PUX-06: minimal, dependency-free i18n foundation. Core surfaces
// (navigation, dashboard hero/onboarding, auth, landing, header) are
// translated; deep expert panels remain English until translated, and
// the locale switcher says so honestly instead of half-translating
// silently. Direction and lang are applied to <html> before hydration
// by LOCALE_BOOTSTRAP_SCRIPT and kept in sync by LocaleProvider.

export const LOCALES = ["en", "ar"] as const;
export type Locale = (typeof LOCALES)[number];
export const DEFAULT_LOCALE: Locale = "en";
export const LOCALE_STORAGE_KEY = "melyron-locale";

export function isLocale(value: unknown): value is Locale {
  return value === "en" || value === "ar";
}

export function directionForLocale(locale: Locale): "ltr" | "rtl" {
  return locale === "ar" ? "rtl" : "ltr";
}

export function readLocale(storage?: Pick<Storage, "getItem"> | null): Locale {
  try {
    const value = storage?.getItem(LOCALE_STORAGE_KEY);
    return isLocale(value) ? value : DEFAULT_LOCALE;
  } catch {
    return DEFAULT_LOCALE;
  }
}

export function writeLocale(
  storage: Pick<Storage, "setItem"> | null | undefined,
  locale: Locale,
): void {
  try {
    storage?.setItem(LOCALE_STORAGE_KEY, locale);
  } catch {
    // Restricted storage must not block language switching.
  }
}

// Runs in <head> before hydration so RTL users never see an LTR flash.
export const LOCALE_BOOTSTRAP_SCRIPT = `try{var l=localStorage.getItem(${JSON.stringify(LOCALE_STORAGE_KEY)});if(l==='ar'||l==='en'){document.documentElement.lang=l;document.documentElement.dir=l==='ar'?'rtl':'ltr'}}catch(e){}`;

const en = {
  "nav.overview": "Overview",
  "nav.datasets": "Datasets",
  "nav.agent": "Agent Workspace",
  "nav.results": "Results & reports",
  "nav.models": "Models",
  "nav.playground": "Playground",
  "nav.runs": "Runs",
  "nav.account": "Account & Security",
  "nav.providers": "AI Providers",
  "nav.group.workspace": "Workspace",
  "nav.group.settings": "Settings",
  "nav.search": "Search datasets, models, runs",
  "nav.feedback": "Feedback & support",
  "shell.workspace": "Melyron Workspace",
  "shell.personal": "Personal workspace",
  "shell.account": "Account",
  "shell.guest": "Guest",
  "shell.signOut": "Sign out",
  "shell.signIn": "Sign in",
  "shell.appearance": "Appearance",
  "shell.light": "Light",
  "shell.dark": "Dark",
  "shell.system": "System",
  "shell.language": "Language",
  "shell.languageNote": "Core screens are translated; expert panels are still in English.",
  "shell.openMenu": "Open account menu",
  "shell.skip": "Skip to content",
  "shell.activeRuns": "active runs",
  "hero.eyebrow": "Melyron workspace",
  "hero.titleA": "From Data to",
  "hero.titleB": "Intelligence.",
  "hero.description":
    "Import tabular data or an image-classification ZIP, then train a model with Standard AutoML — no AI key needed — or ask the Agent when you have a provider configured.",
  "hero.trainFree": "Train without an AI key",
  "hero.importTabular": "Import tabular dataset",
  "hero.importImage": "Add image dataset",
  "hero.askAgent": "Ask the Agent (needs an AI provider)",
  "onboarding.title": "Your first model in three steps",
  "onboarding.step1": "Add a dataset — your file, or a ready-made sample",
  "onboarding.step2": "Train with Standard AutoML — free, no AI key",
  "onboarding.step3": "Review results and predict with your model",
  "onboarding.sampleTabular": "Try a sample table",
  "onboarding.sampleImage": "Try sample images",
  "onboarding.done": "Done",
  "onboarding.openAgent": "Open training",
  "onboarding.openPlayground": "Open Playground",
  "auth.eyebrow": "TABULAR + IMAGE DATA, MADE CLEAR",
  "auth.title": "From raw data to clear decisions.",
  "auth.description":
    "Explore tabular and image datasets, train models with or without an AI provider, and follow each analysis from setup to outcome.",
  "auth.footnote": "Built for careful, reproducible analysis",
  "landing.eyebrow": "PRIVATE BETA",
  "landing.title": "Tabular and image AutoML, without the maze.",
  "landing.description":
    "Melyron turns a CSV or an image ZIP into a trained, evaluated model. Standard AutoML works with no AI key; the optional Agent plans and explains when you connect your own provider.",
  "landing.start": "Create your account",
  "landing.signIn": "Sign in",
  "landing.openWorkspace": "Open workspace",
  "landing.freeTitle": "Free path first",
  "landing.freeBody":
    "Import data, pick a target, and train. No LLM account, API key, or credit card is required for Standard AutoML or image training.",
  "landing.imageTitle": "Images are first-class",
  "landing.imageBody":
    "Image classification has the same lifecycle as tabular: import, profile, train, compare, explain, export, and predict.",
  "landing.limitsTitle": "Honest Beta limits",
  "landing.limitsBody":
    "Image regression and Vision Transformers are not in V1. Datasets are capped per account, and permanent account deletion is not self-service yet.",
  "landing.sampleTitle": "Start with a sample",
  "landing.sampleBody":
    "After signing in, one click creates a sample table or sample image set so your first model takes minutes, not setup.",
} as const;

export type TranslationKey = keyof typeof en;

const ar: Record<TranslationKey, string> = {
  "nav.overview": "نظرة عامة",
  "nav.datasets": "البيانات",
  "nav.agent": "مساحة الوكيل",
  "nav.results": "النتائج والتقارير",
  "nav.models": "النماذج",
  "nav.playground": "التنبؤ",
  "nav.runs": "التشغيلات",
  "nav.account": "الحساب والأمان",
  "nav.providers": "مزودو الذكاء الاصطناعي",
  "nav.group.workspace": "مساحة العمل",
  "nav.group.settings": "الإعدادات",
  "nav.search": "ابحث في البيانات والنماذج والتشغيلات",
  "nav.feedback": "الملاحظات والدعم",
  "shell.workspace": "مساحة عمل Melyron",
  "shell.personal": "مساحة شخصية",
  "shell.account": "الحساب",
  "shell.guest": "زائر",
  "shell.signOut": "تسجيل الخروج",
  "shell.signIn": "تسجيل الدخول",
  "shell.appearance": "المظهر",
  "shell.light": "فاتح",
  "shell.dark": "داكن",
  "shell.system": "النظام",
  "shell.language": "اللغة",
  "shell.languageNote": "الشاشات الأساسية مترجمة؛ لوحات الخبراء ما تزال بالإنجليزية.",
  "shell.openMenu": "فتح قائمة الحساب",
  "shell.skip": "تخطَّ إلى المحتوى",
  "shell.activeRuns": "تشغيلات نشطة",
  "hero.eyebrow": "مساحة عمل Melyron",
  "hero.titleA": "من البيانات إلى",
  "hero.titleB": "الذكاء.",
  "hero.description":
    "استورد بيانات جدولة أو ملف ZIP لتصنيف الصور، ثم درّب نموذجاً بـStandard AutoML — دون مفتاح ذكاء اصطناعي — أو اسأل الوكيل عند تهيئة مزود.",
  "hero.trainFree": "درّب دون مفتاح ذكاء اصطناعي",
  "hero.importTabular": "استيراد بيانات جدولة",
  "hero.importImage": "إضافة بيانات صور",
  "hero.askAgent": "اسأل الوكيل (يحتاج مزود ذكاء اصطناعي)",
  "onboarding.title": "نموذجك الأول في ثلاث خطوات",
  "onboarding.step1": "أضف بيانات — ملفك أو عيّنة جاهزة",
  "onboarding.step2": "درّب بـStandard AutoML — مجاناً ودون مفتاح",
  "onboarding.step3": "راجع النتائج وتنبّأ بنموذجك",
  "onboarding.sampleTabular": "جرّب جدولاً تجريبياً",
  "onboarding.sampleImage": "جرّب صوراً تجريبية",
  "onboarding.done": "تم",
  "onboarding.openAgent": "فتح التدريب",
  "onboarding.openPlayground": "فتح التنبؤ",
  "auth.eyebrow": "بيانات جدولة وصور، بوضوح",
  "auth.title": "من بيانات خام إلى قرارات واضحة.",
  "auth.description":
    "استكشف البيانات الجدولة والصور، ودرّب نماذج مع مزود ذكاء اصطناعي أو بدونه، وتابع كل تحليل من الإعداد إلى النتيجة.",
  "auth.footnote": "مبني لتحليل دقيق قابل لإعادة الإنتاج",
  "landing.eyebrow": "بيتا خاصة",
  "landing.title": "AutoML للجداول والصور، دون متاهة.",
  "landing.description":
    "يحوّل Melyron ملف CSV أو ZIP صور إلى نموذج مدرّب ومقيّم. يعمل Standard AutoML دون مفتاح ذكاء اصطناعي، والوكيل الاختياري يخطط ويشرح عند ربط مزودك.",
  "landing.start": "أنشئ حسابك",
  "landing.signIn": "تسجيل الدخول",
  "landing.openWorkspace": "فتح مساحة العمل",
  "landing.freeTitle": "المسار المجاني أولاً",
  "landing.freeBody":
    "استورد البيانات واختر الهدف ودرّب. لا يلزم حساب LLM أو مفتاح API أو بطاقة ائتمان لـStandard AutoML أو تدريب الصور.",
  "landing.imageTitle": "الصور أساسية لا ملحق",
  "landing.imageBody":
    "لتصنيف الصور دورة الحياة نفسها كالجداول: استيراد، وصف، تدريب، مقارنة، تفسير، تصدير، وتنبؤ.",
  "landing.limitsTitle": "حدود بيتا صريحة",
  "landing.limitsBody":
    "انحدار الصور وVision Transformers خارج V1. للبيانات سقف لكل حساب، والحذف الدائم للحساب ليس ذاتياً بعد.",
  "landing.sampleTitle": "ابدأ بعيّنة",
  "landing.sampleBody":
    "بعد تسجيل الدخول، نقرة واحدة تنشئ جدولاً أو صوراً تجريبية ليأخذ نموذجك الأول دقائق لا إعداداً.",
};

export const dictionaries: Record<Locale, Record<TranslationKey, string>> = { en, ar };

export function translate(locale: Locale, key: TranslationKey): string {
  return dictionaries[locale][key] ?? en[key] ?? key;
}
