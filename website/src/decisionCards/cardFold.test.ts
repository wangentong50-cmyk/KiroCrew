import { describe, expect, it } from 'vitest'
import { EVIDENCE_MAX, FOLD_MIN_HIDDEN, foldAt, type Span } from './cardFold'

/** Parts of the given heights, one under the other. */
const stack = (...heights: number[]): Span[] => {
  let y = 0
  return heights.map(h => { y += h; return [y - h, y] as const })
}

describe('foldAt', () => {
  it('shows everything when a fold would hide less than about four lines', () => {
    const total = EVIDENCE_MAX + FOLD_MIN_HIDDEN - 1
    expect(foldAt(total, total, stack(140, total - 140), [])).toBeNull()
  })

  it('folds at the end of a part, never inside one', () => {
    expect(foldAt(400, 400, stack(140, 60, 100, 100), [])).toBe(200)
  })

  it('folds a long run of checks between two rows', () => {
    const rows = stack(...Array.from({ length: 12 }, () => 35))
    expect(foldAt(420, 420, [[0, 420], ...rows], [])).toBe(210)
  })

  it('cuts one long part between two of its lines', () => {
    const lines = stack(...Array.from({ length: 30 }, () => 20))
    expect(foldAt(600, 600, [[0, 600]], lines)).toBe(220)
  })

  it('folds what the card has no room for, however little that hides', () => {
    expect(foldAt(200, 150, stack(100, 40, 60), [])).toBe(140)
    expect(foldAt(200, 200, stack(100, 40, 60), [])).toBeNull()
  })
})
