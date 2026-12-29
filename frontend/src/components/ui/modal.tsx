"use client";

import { useCallback, useEffect, useId, useRef } from "react";
import type { ReactNode } from "react";
import { X } from "lucide-react";
import { useLocale } from "@/features/i18n/locale-provider";

export function Modal({
  open,
  onClose,
  title,
  description,
  children,
  preventClose = false,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  description?: string;
  children: ReactNode;
  preventClose?: boolean;
}) {
  const { t } = useLocale();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const descriptionId = useId();
  const previousFocusRef = useRef<HTMLElement | null>(null);

  const restoreFocus = useCallback(() => {
    const previousFocus = previousFocusRef.current;
    previousFocusRef.current = null;
    if (previousFocus && document.contains(previousFocus)) previousFocus.focus({ preventScroll: true });
  }, []);

  const handleDialogClose = useCallback(() => {
    restoreFocus();
    if (open) onClose();
  }, [onClose, open, restoreFocus]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      previousFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      dialog.showModal();
      requestAnimationFrame(() => {
        // Prefer the first form field over the header close button.
        const initialFocus = dialog.querySelector<HTMLElement>("[autofocus], input:not([disabled]), select:not([disabled]), textarea:not([disabled])")
          ?? dialog.querySelector<HTMLElement>("button:not([disabled]), [href], [tabindex]:not([tabindex='-1'])");
        initialFocus?.focus({ preventScroll: true });
      });
    }
    if (!open && dialog.open) dialog.close();
  }, [open]);

  return (
    <dialog ref={dialogRef} className="modal" aria-labelledby={titleId} aria-describedby={description ? descriptionId : undefined} onCancel={(event) => { event.preventDefault(); if (!preventClose) dialogRef.current?.close(); }} onClose={handleDialogClose} onClick={(event) => { if (!preventClose && event.target === dialogRef.current) dialogRef.current?.close(); }}>
      <div className="modal-header">
        <h2 id={titleId}>{title}</h2>
        <button className="icon-button" type="button" disabled={preventClose} onClick={() => { if (!preventClose) dialogRef.current?.close(); }} aria-label={t("common.closeDialog")}><X size={18} /></button>
      </div>
      <div className="modal-content">
        {description && <p className="modal-description" id={descriptionId}>{description}</p>}
        {/* CR4-25: children mount only while open, so closed dialogs
            run no effects and keep no fields in the DOM. Form state
            that must survive closing lives in the parent component. */}
        {open ? children : null}
      </div>
    </dialog>
  );
}
