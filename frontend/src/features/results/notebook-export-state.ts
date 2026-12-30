import { isDesktopRuntime } from "../../lib/runtime.ts";

export type NotebookEnvironment = "download" | "colab" | "kaggle";

export const NOTEBOOK_PROVIDERS: Record<
  Exclude<NotebookEnvironment, "download">,
  { label: string; url: string; instructions: string }
> = {
  colab: {
    label: "Google Colab",
    url: "https://colab.research.google.com/",
    instructions:
      "Notebook downloaded. It was not sent to Google automatically: in Colab choose File → Upload notebook, select the downloaded file, then upload your original dataset when the loading cell asks.",
  },
  kaggle: {
    label: "Kaggle",
    url: "https://www.kaggle.com/code",
    instructions:
      "Notebook downloaded. It was not sent to Kaggle automatically: import the downloaded file in Kaggle Notebooks, attach your dataset with Add Input, then set the dataset path in the loading cell.",
  },
};

export function notebookExportLabel(environment: NotebookEnvironment): string {
  if (environment === "colab") return "Open in Colab";
  if (environment === "kaggle") return "Open in Kaggle";
  return "Download Notebook";
}

export function notebookExportNotice(
  environment: NotebookEnvironment,
  desktop: boolean = isDesktopRuntime(),
): string {
  if (environment === "download") {
    return desktop
      ? "Notebook saved to your Downloads folder. Place your original dataset beside it before running."
      : "Portable notebook download started. Place your original dataset beside it before running.";
  }
  if (desktop) {
    return environment === "colab"
      ? "Notebook saved to your Downloads folder. It was not sent to Google automatically: in Colab choose File → Upload notebook, select the file from your Downloads folder, then upload your original dataset when the loading cell asks."
      : "Notebook saved to your Downloads folder. It was not sent to Kaggle automatically: import the file from your Downloads folder in Kaggle Notebooks, attach your dataset with Add Input, then set the dataset path in the loading cell.";
  }
  return NOTEBOOK_PROVIDERS[environment].instructions;
}
