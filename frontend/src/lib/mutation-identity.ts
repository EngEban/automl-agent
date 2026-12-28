/**
 * CR4-22: mutation identity guard. Capture the context (user +
 * entity + generation) before an await; only write results back if
 * the context is still the one the user is looking at. A late result
 * for a previous model/session/user is dropped instead of being
 * written onto the new context.
 */
export interface MutationGuard {
  /** Begin a mutation for `identity`; returns a token to check later. */
  begin(identity: string): number;
  /** Invalidate everything in flight (context switch / unmount). */
  invalidate(): void;
  /** True when `token` is still the latest for the current identity. */
  isCurrent(token: number, identity?: string): boolean;
}

export function createMutationGuard(): MutationGuard {
  let generation = 0;
  let currentIdentity: string | null = null;
  return {
    begin(identity: string): number {
      currentIdentity = identity;
      generation += 1;
      return generation;
    },
    invalidate(): void {
      currentIdentity = null;
      generation += 1;
    },
    isCurrent(token: number, identity?: string): boolean {
      return token === generation
        && (identity === undefined || identity === currentIdentity);
    },
  };
}

export function mutationIdentity(
  userId: string | null | undefined,
  entityId: string | null | undefined,
): string {
  return `${userId ?? "anonymous"}:${entityId ?? "none"}`;
}
