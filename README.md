# Hexspan

A two-player connection game for the browser, based on the classic board game Hex. Join your two sides of the board before your opponent joins theirs.

**Play:** https://ruhanpaul.github.io/hexspan/

## Features

- One phone, or two phones over the internet with an invite link or room code
- Optional swap rule on move 1
- No clock, whole-game clock with added time per move, or a limit on each move, with a different time for each player if wanted
- Boards from 5×5 to 19×19
- Undo, rematch, move review and resuming an unfinished game

## How two-phone play works

The game is one static file, `index.html`. Moves travel between the phones through free public MQTT relays over secure WebSockets. The phone that created the room keeps the official game state and clock. The relays are public and have no uptime guarantee, so use nicknames. To use your own relay, edit the `RELAYS` list in `index.html`.

Made by [ruhanpaul](https://github.com/ruhanpaul)
