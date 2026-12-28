/**
 * CR4-01: after a 401 the request may always be replayed once the
 * session refreshes. The backend rejects an expired access token in
 * the auth dependency before any handler runs, so the original
 * request had no side effect to duplicate (auth routes themselves are
 * excluded by the caller). Refusing to replay unkeyed writes used to
 * turn a routine 15-minute token expiry into a full logout.
 */
export function canRetryAfterAuthRefresh(
  method: string,
  headers: Headers,
): boolean {
  void method;
  void headers;
  return true;
}
