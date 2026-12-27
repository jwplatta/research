#!/usr/bin/env python3
"""Plot how binary wager probability, payoffs, and Kelly sizing interact.

Example:
  python src/sims/kelly_relationships.py --win-rate 95 --win 130 --loss 2000

These charts assume independent, repeated bets with constant probability and
payoffs, fractional bet units, and no costs. Risk fractions apply to bankroll.
"""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


def full_kelly(probability, win, loss):
    """Return constrained Kelly fraction of bankroll at risk."""
    return np.clip((probability * win - (1 - probability) * loss) / win, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--win-rate', type=float, default=95, help='Win probability in percent (default: 95)')
    parser.add_argument('--win', type=float, default=130, help='Profit per winning unit (default: 130)')
    parser.add_argument('--loss', type=float, default=2000, help='Loss per losing unit (default: 2000)')
    parser.add_argument('--kelly-scalar', type=float, default=.25, help='Fraction of full Kelly (default: 0.25)')
    parser.add_argument('--output', type=Path, default=Path('out/simulations/kelly_relationships.png'))
    parser.add_argument('--no-show', action='store_true', help='Save plot without opening a window')
    args = parser.parse_args()
    if not all(math.isfinite(x) for x in (args.win_rate, args.win, args.loss, args.kelly_scalar)):
        parser.error('inputs must be finite')
    if not 0 <= args.win_rate <= 100 or args.win <= 0 or args.loss <= 0 or args.kelly_scalar < 0:
        parser.error('win rate must be 0-100, win and loss positive, and Kelly scalar nonnegative')
    p, win, loss = args.win_rate / 100, args.win, args.loss
    kelly = float(full_kelly(p, win, loss))
    selected = kelly * args.kelly_scalar
    if selected > 1:
        parser.error('Kelly scalar implies risking more than the entire bankroll')
    break_even = loss / (win + loss)
    ev = p * win - (1 - p) * loss
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle(f'Kelly wager relationships | Win {p:.1%}, +${win:,.0f} / -${loss:,.0f} | EV ${ev:+,.2f} per unit', fontsize=14)

    probabilities = np.linspace(0, 1, 1001)
    evs = probabilities * win - (1 - probabilities) * loss
    ax = axes[0, 0]
    ax.plot(probabilities * 100, evs, color='seagreen', label='Expected profit')
    ax.axhline(0, color='gray', linewidth=.8)
    ax.axvline(break_even * 100, color='gray', linestyle='--', label=f'Break-even {break_even:.2%}')
    ax.scatter([p * 100], [ev], color='black', zorder=3)
    ax.set(title='Expected profit vs win rate', xlabel='Win probability (%)', ylabel='Expected profit per unit ($)')
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    kelly_curve = full_kelly(probabilities, win, loss)
    ax.plot(probabilities * 100, kelly_curve * 100, color='darkblue', label='Full Kelly')
    ax.plot(probabilities * 100, np.minimum(kelly_curve * args.kelly_scalar, 1) * 100,
            color='darkorange', label=f'{args.kelly_scalar:g}x Kelly (capped at 100%)')
    ax.axvline(p * 100, color='gray', linestyle='--')
    ax.set(title='Bankroll at risk vs win rate', xlabel='Win probability (%)', ylabel='Bankroll risked (%)', ylim=(0, 102))
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    wins = np.linspace(win * .1, win * 3, 150)
    losses = np.linspace(loss * .1, loss * 2, 150)
    grid = p * wins[None, :] - (1 - p) * losses[:, None]
    scale = max(abs(grid.min()), abs(grid.max()), 1e-12)
    im = ax.pcolormesh(wins, losses, grid, shading='auto', cmap='RdYlGn',
                       norm=TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale))
    if grid.min() < 0 < grid.max():
        ax.contour(wins, losses, grid, levels=[0], colors='black', linewidths=1)
    ax.scatter([win], [loss], marker='x', color='black', s=70, linewidths=2)
    ax.set(title=f'Expected profit at {p:.1%} win rate', xlabel='Win per unit ($)', ylabel='Loss per unit ($)')
    fig.colorbar(im, ax=ax, label='Expected profit per unit ($)')

    ax = axes[1, 1]
    fractions = np.linspace(0, .999, 1000)
    growth = p * np.log1p(fractions * win / loss) + (1 - p) * np.log1p(-fractions)
    ax.plot(fractions * 100, growth * 100, color='purple')
    ax.axhline(0, color='gray', linewidth=.8)
    ax.axvline(kelly * 100, color='darkblue', linestyle='--', label=f'Full Kelly: {kelly:.1%}')
    ax.axvline(selected * 100, color='darkorange', linestyle=':', label=f'Selected: {selected:.1%}')
    ax.set(title='Expected log growth vs risk size', xlabel='Bankroll risked per bet (%)', ylabel='Expected log growth per bet (%)')
    ax.legend(fontsize=8)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1]):
        ax.grid(alpha=.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f'EV: ${ev:+,.2f} per unit; break-even win rate: {break_even:.2%}')
    print(f'Full Kelly: {kelly:.2%}; selected Kelly: {selected:.2%} of bankroll')
    print(f'Plot saved: {args.output}')
    if not args.no_show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
