"use client";

import { useId, useState } from "react";
import type {
  InputHTMLAttributes,
  SelectHTMLAttributes,
} from "react";
import { Eye, EyeOff, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

/**
 * FE-12: after a failed submit, move focus to the first invalid
 * field in DOM order. Deferred to the next frame so React has
 * committed the aria-invalid attributes set by the submit handler.
 */
export function focusFirstInvalidField(form: HTMLFormElement | null): void {
  if (!form) return;
  requestAnimationFrame(() => {
    form.querySelector<HTMLElement>('[aria-invalid="true"]')?.focus();
  });
}

interface FieldProps {
  label: string;
  hint?: string;
  error?: string;
  id?: string;
  className?: string;
}

function FieldMessages({ id, hint, error }: { id: string; hint?: string; error?: string }) {
  return (
    <>
      {hint && !error && <span className="field-hint" id={`${id}-hint`}>{hint}</span>}
      {error && <span className="field-error" id={`${id}-error`} role="alert">{error}</span>}
    </>
  );
}

function combineDescribedBy(existing: string | undefined, generated: string | undefined) {
  const ids = `${existing ?? ""} ${generated ?? ""}`
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  return Array.from(new Set(ids)).join(" ") || undefined;
}

function FieldLabel({ id, label, required }: { id: string; label: string; required?: boolean }) {
  return (
    <label className="field-label" htmlFor={id}>
      {label}
      {required && <span className="field-required" aria-hidden="true"> *</span>}
    </label>
  );
}

export interface TextInputProps extends FieldProps, Omit<InputHTMLAttributes<HTMLInputElement>, "id"> {}

export function TextInput({ label, hint, error, id: providedId, className, ...props }: TextInputProps) {
  const generatedId = useId();
  const id = providedId ?? generatedId;
  const {
    "aria-describedby": userDescribedBy,
    "aria-invalid": userAriaInvalid,
    required,
    ...inputProps
  } = props;
  const describedBy = combineDescribedBy(userDescribedBy, error ? `${id}-error` : hint ? `${id}-hint` : undefined);

  return (
    <div className="field">
      <FieldLabel id={id} label={label} required={required} />
      <input
        {...inputProps}
        className={cn("input", error && "input-error", className)}
        id={id}
        required={required}
        aria-invalid={error ? true : userAriaInvalid ?? false}
        aria-describedby={describedBy}
      />
      <FieldMessages id={id} hint={hint} error={error} />
    </div>
  );
}

export interface PasswordInputProps extends FieldProps, Omit<InputHTMLAttributes<HTMLInputElement>, "id" | "type"> {}

export function PasswordInput({ label, hint, error, id: providedId, className, ...props }: PasswordInputProps) {
  const generatedId = useId();
  const id = providedId ?? generatedId;
  const [visible, setVisible] = useState(false);
  const {
    "aria-describedby": userDescribedBy,
    "aria-invalid": userAriaInvalid,
    required,
    ...inputProps
  } = props;
  const describedBy = combineDescribedBy(userDescribedBy, error ? `${id}-error` : hint ? `${id}-hint` : undefined);

  return (
    <div className="field">
      <FieldLabel id={id} label={label} required={required} />
      <div className="input-with-action">
        <input
          {...inputProps}
          className={cn("input", error && "input-error", className)}
          id={id}
          type={visible ? "text" : "password"}
          required={required}
          aria-invalid={error ? true : userAriaInvalid ?? false}
          aria-describedby={describedBy}
        />
        <button
          className="input-action"
          type="button"
          aria-label={visible ? "Hide password" : "Show password"}
          aria-pressed={visible}
          onClick={() => setVisible((value) => !value)}
        >
          {visible ? <EyeOff size={17} aria-hidden="true" /> : <Eye size={17} aria-hidden="true" />}
        </button>
      </div>
      <FieldMessages id={id} hint={hint} error={error} />
    </div>
  );
}

export interface SelectFieldProps extends FieldProps, Omit<SelectHTMLAttributes<HTMLSelectElement>, "id"> {
  options: Array<{ label: string; value: string; disabled?: boolean }>;
}

export function SelectField({ label, hint, error, id: providedId, className, options, ...props }: SelectFieldProps) {
  const generatedId = useId();
  const id = providedId ?? generatedId;
  const {
    "aria-describedby": userDescribedBy,
    "aria-invalid": userAriaInvalid,
    required,
    ...selectProps
  } = props;
  const describedBy = combineDescribedBy(userDescribedBy, error ? `${id}-error` : hint ? `${id}-hint` : undefined);

  return (
    <div className="field">
      <FieldLabel id={id} label={label} required={required} />
      <div className="select-wrap">
        <select
          {...selectProps}
          className={cn("input select-input", error && "input-error", className)}
          id={id}
          required={required}
          aria-invalid={error ? true : userAriaInvalid ?? false}
          aria-describedby={describedBy}
        >
          {options.map((option) => <option key={option.value} value={option.value} disabled={option.disabled}>{option.label}</option>)}
        </select>
        <ChevronDown size={16} aria-hidden="true" />
      </div>
      <FieldMessages id={id} hint={hint} error={error} />
    </div>
  );
}

export interface CheckboxFieldProps extends FieldProps, Omit<InputHTMLAttributes<HTMLInputElement>, "id" | "type"> {}

export function CheckboxField({ label, hint, error, id: providedId, className, ...props }: CheckboxFieldProps) {
  const generatedId = useId();
  const id = providedId ?? generatedId;
  const {
    "aria-describedby": userDescribedBy,
    "aria-invalid": userAriaInvalid,
    required,
    ...inputProps
  } = props;
  const describedBy = combineDescribedBy(userDescribedBy, error ? `${id}-error` : hint ? `${id}-hint` : undefined);

  return (
    <div className="field">
      <label className="checkbox-field" htmlFor={id}>
        <input
          {...inputProps}
          className={cn("checkbox", className)}
          id={id}
          type="checkbox"
          required={required}
          aria-invalid={error ? true : userAriaInvalid ?? false}
          aria-describedby={describedBy}
        />
        <span>{label}{required && <span className="field-required" aria-hidden="true"> *</span>}</span>
      </label>
      <FieldMessages id={id} hint={hint} error={error} />
    </div>
  );
}

export interface ToggleProps {
  label: string;
  description?: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  disabled?: boolean;
}

export function Toggle({ label, description, checked, onCheckedChange, disabled = false }: ToggleProps) {
  const id = useId();
  return (
    <div className={cn("toggle-field", disabled && "is-disabled")}>
      <div className="toggle-copy">
        <span className="field-label" id={`${id}-label`}>{label}</span>
        {description && <span className="field-hint" id={`${id}-description`}>{description}</span>}
      </div>
      <button
        className={cn("switch", checked && "switch-on")}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-labelledby={`${id}-label`}
        aria-describedby={description ? `${id}-description` : undefined}
        disabled={disabled}
        onClick={() => onCheckedChange(!checked)}
      >
        <span className="switch-thumb" />
      </button>
    </div>
  );
}
