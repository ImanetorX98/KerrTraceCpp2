import {
  Component, Input, Output, EventEmitter,
  ElementRef, ViewChild, AfterViewChecked,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';

@Component({
  selector: 'num-input',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="ni-wrap">
      <button class="ni-btn" (click)="decrement()" [disabled]="value <= min" tabindex="-1">−</button>

      <span class="ni-val" *ngIf="!editing"
            tabindex="0"
            role="spinbutton"
            [attr.aria-valuemin]="min"
            [attr.aria-valuemax]="max"
            [attr.aria-valuenow]="value"
            [attr.aria-valuetext]="display + (unit ? ' ' + unit : '')"
            (click)="startEdit()"
            (keydown)="onDisplayKeydown($event)">
        {{ display }}<span class="ni-unit" *ngIf="unit">{{unit}}</span>
      </span>

      <input class="ni-edit" *ngIf="editing"
             #editInput
             type="number"
             [min]="min" [max]="max" [step]="step"
             [(ngModel)]="editValue"
             (blur)="commitEdit()"
             (keydown.enter)="commitEdit()"
             (keydown.escape)="cancelEdit()">

      <button class="ni-btn" (click)="increment()" [disabled]="value >= max" tabindex="-1">+</button>
    </div>
  `,
  styles: [`
    :host {
      display: inline-flex;
      min-width: 0;
    }

    :host([style*="flex:1"]),
    :host([style*="flex: 1"]) {
      flex: 1 1 0;
      min-width: 0;
    }

    .ni-wrap {
      display: flex;
      align-items: center;
      gap: 0;
      height: 32px;
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      background: var(--well);
      width: 100%;
      min-width: 0;
    }

    .ni-btn {
      width: 28px;
      height: 100%;
      background: transparent;
      border: none;
      color: var(--text-mid);
      font-size: 16px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      transition: background .12s, color .12s;
      flex-shrink: 0;
      user-select: none;
      padding: 0;
      line-height: 1;

      &:hover:not(:disabled) {
        background: var(--raised);
        color: var(--text-hi);
      }

      &:active:not(:disabled) {
        background: var(--line);
      }

      &:disabled {
        color: var(--line-hi);
        cursor: not-allowed;
      }
    }

    .ni-val {
      flex: 1;
      min-width: 0;
      text-align: center;
      font-size: 13px;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      color: var(--text-hi);
      cursor: text;
      user-select: none;
      padding: 0 2px;
      overflow-x: auto;
      scrollbar-width: none;
      white-space: nowrap;
      outline: none;

      &:hover {
        color: var(--text-hi);
        background: var(--raised);
      }

      &:focus-visible {
        background: var(--raised);
        box-shadow: inset 0 0 0 1px var(--accent);
        color: var(--text-hi);
      }

      .ni-unit {
        font-size: 11px;
        color: var(--text-lo);
        margin-left: 4px;
      }
    }

    .ni-edit {
      flex: 1;
      min-width: 0;
      height: 100%;
      background: var(--well);
      border: none;
      border-left: 1px solid var(--line-hi);
      border-right: 1px solid var(--line-hi);
      color: var(--text-hi);
      font-size: 13px;
      font-family: var(--mono);
      text-align: center;
      outline: none;
      padding: 0 4px;

      /* hide browser number spinners */
      &::-webkit-inner-spin-button,
      &::-webkit-outer-spin-button { -webkit-appearance: none; margin: 0; }
      -moz-appearance: textfield;
    }

    /* Fingers: larger targets, and 16px or iOS zooms into the field. */
    @media (pointer: coarse) {
      .ni-wrap { height: 40px; }
      .ni-btn { width: 38px; font-size: 18px; }
      .ni-edit { font-size: 16px; }
    }
  `],
})
export class NumericInputComponent implements AfterViewChecked {
  @Input() value    = 0;
  @Input() min      = 0;
  @Input() max      = 100;
  @Input() step     = 1;
  @Input() decimals = 2;
  @Input() scientific = false;
  @Input() unit     = '';

  @Output() valueChange = new EventEmitter<number>();

  @ViewChild('editInput') editInputRef?: ElementRef<HTMLInputElement>;

  editing   = false;
  editValue = '';
  private needsFocus = false;

  get display(): string {
    return this.scientific ? this.value.toExponential() : this.value.toFixed(this.decimals);
  }

  startEdit() {
    this.editValue  = this.display;
    this.editing    = true;
    this.needsFocus = true;
  }

  ngAfterViewChecked() {
    if (this.needsFocus && this.editInputRef) {
      this.editInputRef.nativeElement.focus();
      this.editInputRef.nativeElement.select();
      this.needsFocus = false;
    }
  }

  commitEdit() {
    const v = parseFloat(this.editValue);
    if (!isNaN(v)) this.emit(v);
    this.editing = false;
  }

  cancelEdit() {
    this.editing = false;
  }

  increment() { this.emit(this.value + this.step); }
  decrement() { this.emit(this.value - this.step); }

  onDisplayKeydown(event: KeyboardEvent) {
    if (event.key === 'ArrowUp' || event.key === 'ArrowRight') {
      event.preventDefault();
      this.increment();
      return;
    }
    if (event.key === 'ArrowDown' || event.key === 'ArrowLeft') {
      event.preventDefault();
      this.decrement();
      return;
    }
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      this.startEdit();
    }
  }

  private emit(v: number) {
    const factor = Math.pow(10, this.decimals + 2);
    v = Math.round(v * factor) / factor;
    v = Math.min(this.max, Math.max(this.min, v));
    // re-round to decimals after clamp
    const f2 = Math.pow(10, this.decimals);
    v = Math.round(v * f2) / f2;
    this.valueChange.emit(v);
  }
}
