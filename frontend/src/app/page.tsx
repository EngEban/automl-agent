import { redirect } from "next/navigation";
import { DEFAULT_AUTH_DESTINATION } from "@/features/auth/auth-utils";

export default function HomePage() {
  redirect(DEFAULT_AUTH_DESTINATION);
}
