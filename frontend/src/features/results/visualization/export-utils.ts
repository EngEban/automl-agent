function csvCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  const raw = typeof value === "object" ? JSON.stringify(value) : String(value);
  // Spreadsheet apps may execute a CSV cell as a formula even when CSV quoting is correct.
  const text = typeof value === "string" && /^[\t\r\n ]*[=+\-@]/.test(raw) ? `'${raw}` : raw;
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

export function visualizationCsv(data: Array<Record<string, unknown>>): string {
  if (data.length === 0) return "";
  const columns = [...new Set(data.flatMap((row) => Object.keys(row)))];
  if (columns.length === 0) return "";
  return [
    columns.map(csvCell).join(","),
    ...data.map((row) => columns.map((column) => csvCell(row[column])).join(",")),
  ].join("\r\n");
}

export function resolveSvgCssVariables(source: string, variables: Record<string, string>): string {
  let resolved = source;
  for (let pass = 0; pass < 6; pass += 1) {
    const next = resolved.replace(/var\(\s*(--[\w-]+)\s*\)/g, (reference, name: string) => variables[name] ?? reference);
    if (next === resolved) break;
    resolved = next;
  }
  return resolved;
}

const SVG_STYLE_PROPERTIES = [
  "color",
  "display",
  "fill",
  "fill-opacity",
  "fill-rule",
  "font-family",
  "font-size",
  "font-style",
  "font-weight",
  "letter-spacing",
  "opacity",
  "stroke",
  "stroke-dasharray",
  "stroke-dashoffset",
  "stroke-linecap",
  "stroke-linejoin",
  "stroke-miterlimit",
  "stroke-opacity",
  "stroke-width",
  "text-anchor",
  "visibility",
];

function svgSourceForExport(svg: SVGSVGElement): string {
  const copy = svg.cloneNode(true) as SVGSVGElement;
  const sourceElements = [svg, ...Array.from(svg.querySelectorAll("*"))];
  const copyElements = [copy, ...Array.from(copy.querySelectorAll("*"))];

  sourceElements.forEach((element, index) => {
    const original = element as SVGElement;
    const exported = copyElements[index] as SVGElement;
    const computed = window.getComputedStyle(original);
    for (const property of SVG_STYLE_PROPERTIES) {
      const value = computed.getPropertyValue(property);
      if (value) exported.style.setProperty(property, value);
    }
  });

  if (!copy.hasAttribute("xmlns")) copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const viewBox = copy.getAttribute("viewBox")?.trim().split(/[\s,]+/).map(Number);
  if (viewBox?.length === 4 && viewBox.every(Number.isFinite)) {
    if (!copy.hasAttribute("width")) copy.setAttribute("width", String(viewBox[2]));
    if (!copy.hasAttribute("height")) copy.setAttribute("height", String(viewBox[3]));
    const background = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    background.setAttribute("x", String(viewBox[0]));
    background.setAttribute("y", String(viewBox[1]));
    background.setAttribute("width", String(viewBox[2]));
    background.setAttribute("height", String(viewBox[3]));
    background.setAttribute("fill", "var(--canvas)");
    copy.insertBefore(background, copy.firstChild);
  }

  const serialized = new XMLSerializer().serializeToString(copy);
  const rootStyle = window.getComputedStyle(document.documentElement);
  const referencedVariables = [...serialized.matchAll(/var\(\s*(--[\w-]+)\s*\)/g)].map((match) => match[1]);
  const variables = Object.fromEntries([...new Set(referencedVariables)].flatMap((name) => {
    const value = rootStyle.getPropertyValue(name).trim();
    return value ? [[name, value]] : [];
  }));
  return resolveSvgCssVariables(serialized, variables);
}

export function downloadCsv(data: Array<Record<string, unknown>>, filename: string): void {
  if (data.length === 0) return;
  const blob = new Blob([visualizationCsv(data)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadSvg(svg: SVGSVGElement | null, filename: string): void {
  if (!svg) return;
  const source = svgSourceForExport(svg);
  const blob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function downloadPng(
  svg: SVGSVGElement | null,
  filename: string,
  width = 1200,
  height = 520,
): Promise<void> {
  if (!svg) return;
  const source = svgSourceForExport(svg);
  const blob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const image = new Image();
  image.onload = () => {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (context) {
      context.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--canvas").trim() || "#ffffff";
      context.fillRect(0, 0, width, height);
      context.drawImage(image, 0, 0, width, height);
      const anchor = document.createElement("a");
      anchor.href = canvas.toDataURL("image/png");
      anchor.download = filename;
      anchor.click();
    }
    URL.revokeObjectURL(url);
  };
  image.src = url;
}
