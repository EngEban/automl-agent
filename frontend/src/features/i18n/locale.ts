// PUX-06: minimal, dependency-free i18n foundation. Core surfaces
// (navigation, dashboard hero/onboarding, auth, landing, header) are
// translated; deep expert panels remain English until translated, and
// the locale switcher says so honestly instead of half-translating
// silently. Direction and lang are applied to <html> before hydration
// by LOCALE_BOOTSTRAP_SCRIPT and kept in sync by LocaleProvider.
//
// The desktop app is English-only (product decision): inside the
// Tauri shell the locale is forced to English regardless of any
// stored preference, and the language switcher is not rendered.
// The web keeps the full English/Arabic choice unchanged.

import { isDesktopRuntime } from "../../lib/runtime.ts";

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

export function readLocale(
  storage?: Pick<Storage, "getItem"> | null,
  desktop: boolean = isDesktopRuntime(),
): Locale {
  // Desktop is English-only: a stored Arabic preference (e.g. from
  // an earlier desktop build) must never surface there.
  if (desktop) return DEFAULT_LOCALE;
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
// On desktop (Tauri globals present) it forces English/LTR instead:
// the desktop app does not support Arabic.
export const LOCALE_BOOTSTRAP_SCRIPT = `try{if(window.__MELYRON_DESKTOP__||window.__TAURI_INTERNALS__||window.__TAURI__){document.documentElement.lang='en';document.documentElement.dir='ltr';document.documentElement.dataset.melyronDesktop='1'}else{var l=localStorage.getItem(${JSON.stringify(LOCALE_STORAGE_KEY)});if(l==='ar'||l==='en'){document.documentElement.lang=l;document.documentElement.dir=l==='ar'?'rtl':'ltr'}}}catch(e){}`;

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
  "search.placeholder": "Dataset, model, or run name…",
  "search.searching": "Searching…",
  "search.unavailable": "Search is unavailable right now. Try again shortly.",
  "search.partial": "Some results could not be loaded; showing what was found.",
  "search.noMatches": "No matches for",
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
  "shell.appNavigation": "Application navigation",
  "shell.primaryNavigation": "Primary navigation",
  "shell.breadcrumb": "Breadcrumb",
  "shell.themePreference": "Theme preference",
  "shell.expandSidebar": "Expand sidebar",
  "shell.collapseSidebar": "Collapse sidebar",
  "shell.openNavigation": "Open navigation",
  "shell.closeNavigation": "Close navigation",
  "shell.activeBadge": "active",
  "shell.signInPrompt": "Sign in to access your workspace.",
  "shell.logoutFailed": "Logout could not be confirmed. Check your connection and try again.",
  "common.closeDialog": "Close dialog",
  "protected.unreachable": "We couldn’t reach the server to check your session. Check your connection and try again.",
  "protected.unverified": "We couldn’t verify your session. Check your connection and try again.",
  "protected.stillUnreachable": "Still couldn't reach the server. Check your connection and try again.",
  "protected.checking": "Checking…",
  "protected.tryAgain": "Try again",
  "protected.toSignIn": "Taking you to sign in…",
  "protected.checkingSession": "Checking your session…",
  "error.title": "Something went wrong",
  "error.body": "Your data is safe. This view failed to load; retrying usually fixes it.",
  "error.supportReference": "Support reference:",
  "error.tryAgain": "Try again",
  "landing.navLabel": "Landing",
  "landing.featuresLabel": "What Melyron does",
  "landing.checkingSession": "Checking your session…",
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
  "landing.desktopTitle": "Melyron on your computer",
  "landing.desktopBody":
    "The desktop app runs the same tabular and image AutoML locally on your CPU — your datasets stay on your machine, no server needed.",
  "landing.desktopDownload": "Download for Windows",
  "landing.desktopUnavailable": "Desktop download coming soon",
  "auth.common.email": "Email address",
  "auth.common.password": "Password",
  "auth.common.confirmPassword": "Confirm password",
  "auth.common.signIn": "Sign in",
  "auth.common.createAccount": "Create account",
  "auth.common.errorTitle": "We couldn’t complete that request",
  "auth.common.validEmail": "Enter a valid email address.",
  "auth.common.passwordTooShort": "Use at least 8 characters.",
  "auth.common.passwordTooLong": "Use at most 72 bytes (some characters count as more than one byte).",
  "auth.common.passwordTooLongShort": "Password must be at most 72 bytes.",
  "auth.common.passwordMismatch": "Passwords do not match.",
  "auth.login.eyebrow": "YOUR WORKSPACE AWAITS",
  "auth.login.title": "Welcome back",
  "auth.login.subtitle": "Sign in to continue your data science work.",
  "auth.login.verifiedTitle": "Email verified",
  "auth.login.verifiedBody": "Your account is active. You can sign in now.",
  "auth.login.deactivatedTitle": "Account deactivated",
  "auth.login.deactivatedBody": "Your account has been deactivated and you have been signed out. Contact support if you need help restoring access.",
  "auth.login.emailChangedTitle": "Email updated",
  "auth.login.emailChangedBody": "Your email address has been changed. Sign in with the new address.",
  "auth.login.resetDoneTitle": "Password updated",
  "auth.login.resetDoneBody": "Sign in with your new password.",
  "auth.login.checkInboxTitle": "Check your inbox",
  "auth.login.registeredTitle": "Account created",
  "auth.login.registeredBody": "Email verification is required before sign-in. Check your inbox for the verification link.",
  "auth.login.registeredDesktopBody": "Your local account is ready. Sign in to start.",
  "auth.login.googleFinishingTitle": "Finishing Google sign-in",
  "auth.login.googleFinishingBody": "Restoring your secure application session…",
  "auth.login.googleErrorTitle": "Google sign-in could not continue",
  "auth.login.googleButton": "Continue with Google",
  "auth.login.emailDivider": "or continue with email",
  "auth.login.passwordPlaceholder": "Enter your password",
  "auth.login.enterPassword": "Enter your password.",
  "auth.login.forgotPassword": "Forgot password?",
  "auth.login.resendVerification": "Resend verification email",
  "auth.login.newToMelyron": "New to Melyron?",
  "auth.login.emailFirst": "Enter your email address first, then request a new link.",
  "auth.login.sendFailed": "We could not send that email. Please try again shortly.",
  "auth.login.googleRestoreFailed": "Google sign-in completed, but the application session could not be restored. Please try again.",
  "auth.login.googleConfirmFailed": "We could not confirm your Google sign-in. Please try again.",
  "auth.login.googleStartFailed": "Google sign-in could not be started. Please try again.",
  "auth.reset.eyebrow": "ACCOUNT RECOVERY",
  "auth.reset.title": "Set a new password",
  "auth.reset.subtitle": "Choose a new password for your Melyron account.",
  "auth.reset.newPassword": "New password",
  "auth.reset.newPasswordPlaceholder": "At least 8 characters",
  "auth.reset.confirmPlaceholder": "Repeat your new password",
  "auth.reset.updateButton": "Update password",
  "auth.reset.linkExpired": "Link expired?",
  "auth.reset.backToSignIn": "Back to sign in",
  "auth.reset.requestNew": "and request a new one.",
  "auth.reset.invalidLink": "This reset link is invalid or has expired. Request a new one below.",
  "auth.register.eyebrow": "A CLEARER WAY TO BUILD",
  "auth.register.title": "Create your account",
  "auth.register.subtitle": "Start exploring data and building better models.",
  "auth.register.passwordPlaceholder": "Create a password",
  "auth.register.confirmPlaceholder": "Enter your password again",
  "auth.register.inviteCode": "Beta invite code",
  "auth.register.invitePlaceholder": "Your invite code",
  "auth.register.termsAccept": "I accept the Beta terms and privacy notice",
  "auth.register.readPrefix": "Read the",
  "auth.register.termsLink": "Beta terms",
  "auth.register.readMiddle": "and",
  "auth.register.privacyLink": "privacy notice",
  "auth.register.readSuffix": "before registering.",
  "auth.register.closed": "Registration is currently closed — Melyron is in private Beta. Existing accounts can sign in.",
  "auth.register.modeUnknown": "Checking whether registration is open…",
  "auth.register.modeUnavailable": "Could not reach the local backend. Make sure the app finished starting, then retry.",
  "auth.register.modeRetry": "Retry",
  "auth.register.alreadyHave": "Already have an account?",
  "auth.register.acceptTermsError": "Please accept the Beta terms and privacy notice to register.",
  "auth.register.inviteRequiredError": "Enter your Beta invite code to register.",
  "auth.strength.label": "Password strength",
  "auth.strength.empty": "Add a password",
  "auth.strength.started": "Getting started",
  "auth.strength.good": "Good",
  "auth.strength.strong": "Strong",
  "auth.strength.hint": "Use at least 8 characters. A longer password with a mix of characters is stronger.",
  "auth.error.timeout": "The request took too long. Please check your connection and try again.",
  "auth.error.deactivated": "This account has been deactivated. Contact support if you need help restoring access.",
  "auth.error.verifyEmail": "Please verify your email before signing in.",
  "auth.error.emailRegistered": "An account with this email already exists.",
  "auth.error.incorrectCredentials": "The email or password is incorrect.",
  "auth.error.checkInfo": "Please check the information and try again.",
  "auth.error.unavailable": "The service is temporarily unavailable. Please try again shortly.",
  "auth.error.loginFailed": "We could not sign you in. Please check your details and try again.",
  "auth.error.registerFailed": "We could not create your account. Please check your details and try again.",
  "auth.error.loginRetry": "We could not sign you in. Please try again.",
  "auth.error.registerRetry": "We could not create your account. Please try again.",
  "auth.google.cancelled": "Google sign-in was cancelled. You can try again or use your email and password.",
  "auth.google.notConfigured": "Google sign-in is not configured. Use email and password or contact support.",
  "auth.google.invalidState": "This Google sign-in expired or could not be verified. Start again.",
  "auth.google.invalidResponse": "Google could not verify this sign-in. Please try again.",
  "auth.google.accountConflict": "An account already uses this email. Sign in with that account; automatic linking is disabled.",
  "auth.google.accountInactive": "This account is inactive or deactivated. Contact support.",
  "auth.google.providerUnavailable": "Google sign-in is temporarily unavailable. Please try again shortly.",
  "auth.google.registrationClosed": "Melyron is in private Beta and new Google sign-ups are invite-only or closed. Existing accounts can still sign in.",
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
  "search.placeholder": "اسم مجموعة بيانات أو نموذج أو تشغيل…",
  "search.searching": "جارٍ البحث…",
  "search.unavailable": "البحث غير متاح الآن. حاول مجددًا بعد قليل.",
  "search.partial": "تعذّر تحميل بعض النتائج؛ نعرض ما تم العثور عليه.",
  "search.noMatches": "لا توجد نتائج مطابقة لـ",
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
  "shell.appNavigation": "تنقّل التطبيق",
  "shell.primaryNavigation": "التنقّل الرئيسي",
  "shell.breadcrumb": "مسار التنقّل",
  "shell.themePreference": "تفضيل المظهر",
  "shell.expandSidebar": "توسيع الشريط الجانبي",
  "shell.collapseSidebar": "طيّ الشريط الجانبي",
  "shell.openNavigation": "فتح التنقّل",
  "shell.closeNavigation": "إغلاق التنقّل",
  "shell.activeBadge": "نشطة",
  "shell.signInPrompt": "سجّل الدخول للوصول إلى مساحة عملك.",
  "shell.logoutFailed": "تعذّر تأكيد تسجيل الخروج. تحقق من اتصالك وحاول مجددًا.",
  "common.closeDialog": "إغلاق الحوار",
  "protected.unreachable": "تعذّر الوصول إلى الخادم للتحقق من جلستك. تحقق من اتصالك وحاول مجددًا.",
  "protected.unverified": "تعذّر التحقق من جلستك. تحقق من اتصالك وحاول مجددًا.",
  "protected.stillUnreachable": "ما زال تعذّر الوصول إلى الخادم. تحقق من اتصالك وحاول مجددًا.",
  "protected.checking": "جارٍ التحقق…",
  "protected.tryAgain": "حاول مجددًا",
  "protected.toSignIn": "جارٍ نقلك إلى تسجيل الدخول…",
  "protected.checkingSession": "جارٍ التحقق من جلستك…",
  "error.title": "حدث خطأ ما",
  "error.body": "بياناتك آمنة. تعذّر تحميل هذا العرض؛ إعادة المحاولة تصلحه عادةً.",
  "error.supportReference": "مرجع الدعم:",
  "error.tryAgain": "حاول مجددًا",
  "landing.navLabel": "الصفحة الرئيسية",
  "landing.featuresLabel": "ما الذي يقدمه Melyron",
  "landing.checkingSession": "جارٍ التحقق من جلستك…",
  "hero.eyebrow": "مساحة عمل Melyron",
  "hero.titleA": "من البيانات إلى",
  "hero.titleB": "الذكاء.",
  "hero.description":
    "استورد بيانات جدولية أو ملف ZIP لتصنيف الصور، ثم درّب نموذجاً بـStandard AutoML — دون مفتاح ذكاء اصطناعي — أو اسأل الوكيل عند تهيئة مزود.",
  "hero.trainFree": "درّب دون مفتاح ذكاء اصطناعي",
  "hero.importTabular": "استيراد بيانات جدولية",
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
  "auth.eyebrow": "بيانات جدولية وصور، بوضوح",
  "auth.title": "من بيانات خام إلى قرارات واضحة.",
  "auth.description":
    "استكشف البيانات الجدولية والصور، ودرّب نماذج مع مزود ذكاء اصطناعي أو بدونه، وتابع كل تحليل من الإعداد إلى النتيجة.",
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
  "landing.desktopTitle": "Melyron على جهازك",
  "landing.desktopBody":
    "يشغّل تطبيق سطح المكتب AutoML نفسه للجداول والصور محلياً على معالج جهازك — بياناتك تبقى على جهازك، دون حاجة إلى خادم.",
  "landing.desktopDownload": "تنزيل لنظام Windows",
  "landing.desktopUnavailable": "تنزيل سطح المكتب قريباً",
  "auth.common.email": "البريد الإلكتروني",
  "auth.common.password": "كلمة المرور",
  "auth.common.confirmPassword": "تأكيد كلمة المرور",
  "auth.common.signIn": "تسجيل الدخول",
  "auth.common.createAccount": "إنشاء الحساب",
  "auth.common.errorTitle": "تعذّر إكمال هذا الطلب",
  "auth.common.validEmail": "أدخل بريداً إلكترونياً صالحاً.",
  "auth.common.passwordTooShort": "استخدم 8 أحرف على الأقل.",
  "auth.common.passwordTooLong": "استخدم 72 بايت كحد أقصى (بعض الأحرف تُحسب بأكثر من بايت).",
  "auth.common.passwordTooLongShort": "يجب ألا تتجاوز كلمة المرور 72 بايت.",
  "auth.common.passwordMismatch": "كلمتا المرور غير متطابقتين.",
  "auth.login.eyebrow": "مساحة عملك بانتظارك",
  "auth.login.title": "أهلاً بعودتك",
  "auth.login.subtitle": "سجّل الدخول لمتابعة عملك في علم البيانات.",
  "auth.login.verifiedTitle": "تم التحقق من البريد",
  "auth.login.verifiedBody": "حسابك مفعّل. يمكنك تسجيل الدخول الآن.",
  "auth.login.deactivatedTitle": "الحساب معطّل",
  "auth.login.deactivatedBody": "تم تعطيل حسابك وتسجيل خروجك. تواصل مع الدعم إن احتجت مساعدة لاستعادة الوصول.",
  "auth.login.emailChangedTitle": "تم تحديث البريد",
  "auth.login.emailChangedBody": "تم تغيير بريدك الإلكتروني. سجّل الدخول بالعنوان الجديد.",
  "auth.login.resetDoneTitle": "تم تحديث كلمة المرور",
  "auth.login.resetDoneBody": "سجّل الدخول بكلمة المرور الجديدة.",
  "auth.login.checkInboxTitle": "تحقق من بريدك الوارد",
  "auth.login.registeredTitle": "تم إنشاء الحساب",
  "auth.login.registeredBody": "التحقق من البريد مطلوب قبل تسجيل الدخول. تحقق من بريدك الوارد لرابط التحقق.",
  "auth.login.registeredDesktopBody": "حسابك المحلي جاهز. سجّل الدخول للبدء.",
  "auth.login.googleFinishingTitle": "جارٍ إكمال تسجيل الدخول عبر Google",
  "auth.login.googleFinishingBody": "جارٍ استعادة جلسة التطبيق الآمنة…",
  "auth.login.googleErrorTitle": "تعذّر متابعة تسجيل الدخول عبر Google",
  "auth.login.googleButton": "المتابعة عبر Google",
  "auth.login.emailDivider": "أو تابع بالبريد الإلكتروني",
  "auth.login.passwordPlaceholder": "أدخل كلمة المرور",
  "auth.login.enterPassword": "أدخل كلمة المرور.",
  "auth.login.forgotPassword": "نسيت كلمة المرور؟",
  "auth.login.resendVerification": "إعادة إرسال بريد التحقق",
  "auth.login.newToMelyron": "جديد على Melyron؟",
  "auth.login.emailFirst": "أدخل بريدك الإلكتروني أولاً، ثم اطلب رابطاً جديداً.",
  "auth.login.sendFailed": "تعذّر إرسال هذا البريد. حاول مرة أخرى بعد قليل.",
  "auth.login.googleRestoreFailed": "اكتمل تسجيل الدخول عبر Google، لكن تعذّرت استعادة جلسة التطبيق. حاول مرة أخرى.",
  "auth.login.googleConfirmFailed": "تعذّر تأكيد تسجيل دخولك عبر Google. حاول مرة أخرى.",
  "auth.login.googleStartFailed": "تعذّر بدء تسجيل الدخول عبر Google. حاول مرة أخرى.",
  "auth.reset.eyebrow": "استعادة الحساب",
  "auth.reset.title": "تعيين كلمة مرور جديدة",
  "auth.reset.subtitle": "اختر كلمة مرور جديدة لحسابك في Melyron.",
  "auth.reset.newPassword": "كلمة المرور الجديدة",
  "auth.reset.newPasswordPlaceholder": "8 أحرف على الأقل",
  "auth.reset.confirmPlaceholder": "كرّر كلمة المرور الجديدة",
  "auth.reset.updateButton": "تحديث كلمة المرور",
  "auth.reset.linkExpired": "انتهت صلاحية الرابط؟",
  "auth.reset.backToSignIn": "العودة لتسجيل الدخول",
  "auth.reset.requestNew": "واطلب رابطاً جديداً.",
  "auth.reset.invalidLink": "رابط الاستعادة هذا غير صالح أو منتهي الصلاحية. اطلب رابطاً جديداً أدناه.",
  "auth.register.eyebrow": "طريقة أوضح للبناء",
  "auth.register.title": "أنشئ حسابك",
  "auth.register.subtitle": "ابدأ استكشاف البيانات وبناء نماذج أفضل.",
  "auth.register.passwordPlaceholder": "أنشئ كلمة مرور",
  "auth.register.confirmPlaceholder": "أدخل كلمة المرور مرة أخرى",
  "auth.register.inviteCode": "رمز دعوة البيتا",
  "auth.register.invitePlaceholder": "رمز الدعوة الخاص بك",
  "auth.register.termsAccept": "أوافق على شروط البيتا وإشعار الخصوصية",
  "auth.register.readPrefix": "اقرأ",
  "auth.register.termsLink": "شروط البيتا",
  "auth.register.readMiddle": "و",
  "auth.register.privacyLink": "إشعار الخصوصية",
  "auth.register.readSuffix": "قبل التسجيل.",
  "auth.register.closed": "التسجيل مغلق حالياً — Melyron في بيتا خاصة. الحسابات الحالية يمكنها تسجيل الدخول.",
  "auth.register.modeUnknown": "جارٍ التحقق مما إذا كان التسجيل مفتوحاً…",
  "auth.register.modeUnavailable": "تعذّر الوصول إلى الخادم المحلي. تأكد أن التطبيق أكمل بدء التشغيل ثم أعد المحاولة.",
  "auth.register.modeRetry": "إعادة المحاولة",
  "auth.register.alreadyHave": "لديك حساب بالفعل؟",
  "auth.register.acceptTermsError": "يرجى الموافقة على شروط البيتا وإشعار الخصوصية للتسجيل.",
  "auth.register.inviteRequiredError": "أدخل رمز دعوة البيتا للتسجيل.",
  "auth.strength.label": "قوة كلمة المرور",
  "auth.strength.empty": "أضف كلمة مرور",
  "auth.strength.started": "بداية جيدة",
  "auth.strength.good": "جيدة",
  "auth.strength.strong": "قوية",
  "auth.strength.hint": "استخدم 8 أحرف على الأقل. كلمة مرور أطول بمزيج من الأحرف تكون أقوى.",
  "auth.error.timeout": "استغرق الطلب وقتاً طويلاً. تحقق من اتصالك وحاول مرة أخرى.",
  "auth.error.deactivated": "هذا الحساب معطّل. تواصل مع الدعم إن احتجت مساعدة لاستعادة الوصول.",
  "auth.error.verifyEmail": "يرجى التحقق من بريدك الإلكتروني قبل تسجيل الدخول.",
  "auth.error.emailRegistered": "يوجد حساب بهذا البريد الإلكتروني بالفعل.",
  "auth.error.incorrectCredentials": "البريد الإلكتروني أو كلمة المرور غير صحيحة.",
  "auth.error.checkInfo": "يرجى التحقق من المعلومات والمحاولة مرة أخرى.",
  "auth.error.unavailable": "الخدمة غير متاحة مؤقتاً. حاول مرة أخرى بعد قليل.",
  "auth.error.loginFailed": "تعذّر تسجيل دخولك. تحقق من بياناتك وحاول مرة أخرى.",
  "auth.error.registerFailed": "تعذّر إنشاء حسابك. تحقق من بياناتك وحاول مرة أخرى.",
  "auth.error.loginRetry": "تعذّر تسجيل دخولك. حاول مرة أخرى.",
  "auth.error.registerRetry": "تعذّر إنشاء حسابك. حاول مرة أخرى.",
  "auth.google.cancelled": "تم إلغاء تسجيل الدخول عبر Google. يمكنك المحاولة مرة أخرى أو استخدام بريدك وكلمة المرور.",
  "auth.google.notConfigured": "تسجيل الدخول عبر Google غير مهيأ. استخدم البريد وكلمة المرور أو تواصل مع الدعم.",
  "auth.google.invalidState": "انتهت صلاحية تسجيل الدخول عبر Google هذا أو تعذّر التحقق منه. ابدأ من جديد.",
  "auth.google.invalidResponse": "تعذّر على Google التحقق من تسجيل الدخول هذا. حاول مرة أخرى.",
  "auth.google.accountConflict": "يوجد حساب يستخدم هذا البريد بالفعل. سجّل الدخول بذلك الحساب؛ الربط التلقائي معطّل.",
  "auth.google.accountInactive": "هذا الحساب غير نشط أو معطّل. تواصل مع الدعم.",
  "auth.google.providerUnavailable": "تسجيل الدخول عبر Google غير متاح مؤقتاً. حاول مرة أخرى بعد قليل.",
  "auth.google.registrationClosed": "Melyron في بيتا خاصة والتسجيل الجديد عبر Google بالدعوة فقط أو مغلق. الحسابات الحالية يمكنها تسجيل الدخول.",

};

export const dictionaries: Record<Locale, Record<TranslationKey, string>> = { en, ar };

export function translate(locale: Locale, key: TranslationKey): string {
  return dictionaries[locale][key] ?? en[key] ?? key;
}

/**
 * FE-2: number/date formatting follows the selected UI locale, not the
 * browser locale. Arabic uses Latin digits (nu-latn) so counts, metrics,
 * and dates stay comparable with the technical values around them.
 */
export function intlLocale(locale: Locale): string {
  return locale === "ar" ? "ar-EG-u-nu-latn" : "en-US";
}

export function formatNumber(
  locale: Locale,
  value: number,
  options?: Intl.NumberFormatOptions,
): string {
  return new Intl.NumberFormat(intlLocale(locale), options).format(value);
}

export function formatDate(
  locale: Locale,
  value: Date | string | number,
  options?: Intl.DateTimeFormatOptions,
): string {
  const date = value instanceof Date ? value : new Date(value);
  return new Intl.DateTimeFormat(intlLocale(locale), options).format(date);
}

/**
 * Selected locale outside React (module-level formatters in deep panels).
 * Reads the same storage the provider syncs from; SSR/tests get the
 * default, and desktop always gets English. Panels that must
 * reformat live on switch should use the bound formatters from
 * useLocale instead.
 */
export function currentLocale(): Locale {
  try {
    return readLocale(typeof window === "undefined" ? null : window.localStorage);
  } catch {
    return DEFAULT_LOCALE;
  }
}
