// PUX-05: one-click tabular sample. Deterministic synthetic data with
// a learnable signal, generated in the browser and uploaded through
// the existing authenticated upload path — no new backend surface and
// no third-party dataset licensing question.

export const SAMPLE_TABULAR_NAME = "Sample customers (try me)";
export const SAMPLE_TABULAR_TARGET = "churned";
export const SAMPLE_IMAGE_NAME = "Sample shapes (try me)";

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function buildSampleTabularCsv(rows = 240): string {
  const random = seededRandom(20261226);
  const plans = ["basic", "plus", "premium"];
  const lines = [
    "tenure_months,monthly_spend,support_tickets,logins_last_month,plan,region,churned",
  ];
  for (let index = 0; index < rows; index += 1) {
    const tenure = Math.max(1, Math.round(random() * 60));
    const spend = Math.round((15 + random() * 120) * 100) / 100;
    const tickets = Math.floor(random() * 6);
    const logins = Math.floor(random() * 30);
    const plan = plans[Math.floor(random() * plans.length)];
    const region = ["north", "south", "east", "west"][Math.floor(random() * 4)];
    // Churn risk falls with tenure/logins and rises with tickets, so a
    // first model finds real signal instead of noise.
    const risk =
      0.55 - tenure / 140 - logins / 90 + tickets * 0.09 + (plan === "basic" ? 0.08 : 0);
    const churned = random() < Math.min(0.92, Math.max(0.04, risk)) ? "yes" : "no";
    lines.push([tenure, spend, tickets, logins, plan, region, churned].join(","));
  }
  return lines.join("\n") + "\n";
}

export function sampleTabularFile(): File {
  return new File([buildSampleTabularCsv()], "melyron-sample-customers.csv", {
    type: "text/csv",
  });
}

export interface OnboardingProgress {
  hasDataset: boolean;
  hasRun: boolean;
  hasModel: boolean;
  completedSteps: number;
  isFirstRun: boolean;
  isComplete: boolean;
}

export function onboardingProgress(summary: {
  datasets_total: number;
  runs_total: number;
  models_total: number;
} | null): OnboardingProgress {
  const hasDataset = (summary?.datasets_total ?? 0) > 0;
  const hasRun = (summary?.runs_total ?? 0) > 0;
  const hasModel = (summary?.models_total ?? 0) > 0;
  const completedSteps = [hasDataset, hasRun, hasModel].filter(Boolean).length;
  return {
    hasDataset,
    hasRun,
    hasModel,
    completedSteps,
    isFirstRun: summary !== null && !hasDataset && !hasRun && !hasModel,
    isComplete: hasDataset && hasRun && hasModel,
  };
}
