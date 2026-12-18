#!/usr/bin/env python3
"""Turn match PGN files into the game list the board's Watch mode shows.

usage: python3 web/pgn2json.py web/match_games.json "Against full-strength Stockfish=docs/games/stockfish-full.pgn" ...
Each argument after the output is "<group name>=<pgn file>".
"""
import json, re, sys

def games(text):
    for block in re.split(r'\n\s*\n(?=\[)', text.strip()):
        head = dict(re.findall(r'\[(\w+) "([^"]*)"\]', block))
        body = re.sub(r'\[[^\]]*\]', '', block)
        last = re.findall(r'\{([^}]*)\}\s*(?:1-0|0-1|1/2-1/2|\*)\s*$', body)
        body = re.sub(r'\{[^}]*\}', ' ', body)
        body = re.sub(r'\d+\.(\.\.)?', ' ', body)
        toks = [t for t in body.split() if t not in ('1-0', '0-1', '1/2-1/2', '*')]
        if head.get('White') and toks:
            yield head, toks, (last[0].strip() if last else '')

def why(head, moves, note):
    r = head.get('Result', '*'); term = head.get('Termination', '')
    if moves[-1].endswith('#'): return 'Checkmate.'
    if 'time' in term: return 'Lost on time.'
    if r == '1/2-1/2':
        n = note.lower()
        if 'repetition' in n: return 'Draw by repetition.'
        if 'stalemate' in n: return 'Draw by stalemate.'
        if '50' in n or 'fifty' in n: return 'Draw by the fifty move rule.'
        if 'material' in n: return 'Draw, not enough pieces left to mate.'
        return 'Draw.'
    if note: return note.rstrip('.') + '.'
    return 'Decided game.'

out = []
for arg in sys.argv[2:]:
    group, path = arg.split('=', 1)
    for head, moves, note in games(open(path).read()):
        g = {'e': group, 'w': head['White'], 'b': head['Black'], 'r': head.get('Result', '*'),
             'tc': 'Time control ' + head.get('TimeControl', '?').replace('+', ' sec + ') + ' sec a move',
             'why': why(head, moves, note), 'm': moves}
        if head.get('FEN'): g['fen'] = head['FEN']
        out.append(g)
json.dump(out, open(sys.argv[1], 'w'), separators=(',', ':'))
print(f'{len(out)} games')
