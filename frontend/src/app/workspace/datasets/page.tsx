import type { Metadata } from "next";
import { DatasetsPage } from "@/features/datasets/datasets-page";

export const metadata: Metadata = { title: "Datasets" };

export default function WorkspaceDatasetsRoute() {
  return <><DatasetsPage /></>;
}
