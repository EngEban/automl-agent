import type { LocalExplanationContribution } from "@/features/models/model-playground-api";

export function topLocalContributions(contributions: LocalExplanationContribution[]) {
  const valid = contributions.filter((item) =>
    Number.isFinite(item.contribution)
    && Number.isFinite(item.relative_contribution)
    && item.relative_contribution >= 0,
  );
  return {
    positive: valid
      .filter((item) => item.contribution > 0)
      .sort((left, right) => right.contribution - left.contribution)
      .slice(0, 5),
    negative: valid
      .filter((item) => item.contribution < 0)
      .sort((left, right) => left.contribution - right.contribution)
      .slice(0, 5),
  };
}
