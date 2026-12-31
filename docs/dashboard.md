# The dashboard

`amnis web` serves it from `amnis/server/ui/`: plain HTML, CSS, and JavaScript modules, without a build step or a
framework. The browser loads the files as they are in the repository, so a change shows after a reload.

| File | Holds |
|---|---|
| `index.html`, `theme.js` | The frame, and the chosen theme before the first paint |
| `style.css` | Everything visual; colours are the variables at the top |
| `lib.js` | Building elements, requests, dialogs, words, dates |
| `app.js` | Addresses, the search field, commands, keys, and the check for news |
| `home.js`, `river.js` | The front page and its drawing |
| `facts.js` | The list, the open fact, adding, erasing, several at once |
| `library.js`, `markdown.js` | Reading the wiki and notes |
| `talks.js`, `search.js`, `map.js`, `upkeep.js` | One section each |

## Rules

- **Text from the store is only ever text.** `el()` creates elements and text nodes; nothing builds HTML from strings.
  Facts come from agents, and agents read the web.
- **Nothing inline, nothing external.** The content security policy allows files from this server and nothing else. The
  fonts, Libre Franklin and Literata, are bundled under the SIL Open Font License.
- **The address is the state.** `#/facts?tag=work&open=ID` can be bookmarked, and the back button works.
- **Never pull the page away from someone.** The page asks `/api/pulse` every six seconds. A view that hears of a change
  decides whether to redraw, and leaves open edits alone.
- **Numbers are real.** The river counts the facts in force at each moment, from the dates in the store.

## Colours

Each kind of fact keeps the colour it got when it was first used (`by_age` in `/api/categories`); after six kinds the
rest are grey. The six colours were checked for light and dark ground separately: neighbours stay apart for the common
forms of colour blindness and in normal vision. Three of the light ones have less than 3:1 contrast with the page, so a
kind is always named next to its colour. Magenta is kept for one thing, the marker: where you are, and what waits.

## Trying it

Run it on invented data, never on your own:

```bash
AMNIS_DATA_DIR=$(mktemp -d) amnis web --port 8900
```
