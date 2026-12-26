# Hexspan

A two-player connection game for the browser, based on the classic board game Hex. Join your two sides of the board before your opponent joins theirs.

**Play:** https://ruhanpaul.github.io/hexspan/

## Features

- One phone, or two phones over the internet with an invite link or room code
- Team games for up to 12 people and bots in any mix, on one phone or on everyone's own phones, with a lobby to choose, swap and shuffle teams. Each bot has its own level
- Chat in online games, with your team only or with everyone
- Eight computer levels, from Newcomer to Maximum, which decide for themselves when to swap
- Analysis board: win chances, best moves, game graph, move review with accuracy, variations, and copy and paste of games
- Optional swap rule on move 1
- No clock, whole-game clock with added time per move, or a limit on each move, with a different time for each player if wanted
- Every board size from 5×5 to 19×19, odd and even
- Undo, rematch, move review and resuming an unfinished game

## How the engine works

`engine/hex.c` is the engine: a compact neural network suggests moves and judges who is winning, a tree search reads ahead, and a separate check finds connections that can no longer be broken. It is compiled to WebAssembly and runs entirely on the player's own device through `engine/brain.js`. The network's weights are in `engine/net.bin`, and `engine/openings.json` holds the win chance of every opening tile, used for swap decisions.

## Self-training

Each night, `.github/workflows/train.yml` runs one round on GitHub's machines, never on a player's phone. Four machines play varied swap-rule games while a larger teacher network judges the positions (`collect.sh`). Two candidate networks then learn from them (`learn.sh`). The candidates play each other, and the better one plays the live network (`judge.py`). The site is updated only if the new network wins. Results are kept in `training/history.json`. To start a round by hand, or to turn it off, open the Actions tab and choose "Nightly training".

## How two-phone play works

The site is made of static files. Moves travel between the phones through free public MQTT relays over secure WebSockets. The phone that created the room keeps the official game state and clock. The relays are public and have no uptime guarantee, so use nicknames. To use your own relay, edit the `RELAYS` list in `index.html`.

Made by [ruhanpaul](https://github.com/ruhanpaul)
