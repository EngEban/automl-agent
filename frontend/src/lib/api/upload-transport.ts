export interface UploadProgress {
  loaded: number;
  total: number | null;
}

/** XHR is used only for multipart requests so callers can observe upload progress. */
export function xhrUpload(
  url: string,
  init: RequestInit,
  body: FormData,
  onProgress: (progress: UploadProgress) => void,
): Promise<Response> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const signal = init.signal;
    let settled = false;

    const cleanup = () => signal?.removeEventListener("abort", abortRequest);
    const finish = (callback: () => void) => {
      if (settled) return;
      settled = true;
      cleanup();
      callback();
    };
    const abortRequest = () => xhr.abort();

    xhr.open(init.method ?? "POST", url, true);
    xhr.withCredentials = init.credentials === "include";
    new Headers(init.headers).forEach((value, name) => xhr.setRequestHeader(name, value));
    xhr.upload.onprogress = (event) => {
      onProgress({
        loaded: event.loaded,
        total: event.lengthComputable ? event.total : null,
      });
    };
    xhr.onerror = () => finish(() => reject(new TypeError("Network request failed")));
    xhr.onabort = () => finish(() => reject(new DOMException("Request aborted", "AbortError")));
    xhr.onload = () => finish(() => {
      if (xhr.status === 0) {
        reject(new TypeError("Network request failed"));
        return;
      }
      const responseHeaders = new Headers();
      for (const line of xhr.getAllResponseHeaders().trim().split(/[\r\n]+/)) {
        if (!line) continue;
        const separator = line.indexOf(":");
        if (separator > 0) {
          responseHeaders.append(line.slice(0, separator).trim(), line.slice(separator + 1).trim());
        }
      }
      const status = xhr.status === 1223 ? 204 : xhr.status;
      const responseBody = [204, 205, 304].includes(status) ? null : xhr.responseText;
      resolve(new Response(responseBody, {
        status,
        statusText: xhr.statusText,
        headers: responseHeaders,
      }));
    });

    if (signal?.aborted) {
      finish(() => reject(signal.reason ?? new DOMException("Request aborted", "AbortError")));
      return;
    }
    signal?.addEventListener("abort", abortRequest, { once: true });
    xhr.send(body);
  });
}
