"""Writes the four guides (web/public/white-elephant.html and its three sisters) from the text below, so they
share one frame. Run: python tools/site/guides.py

A guide answers the question somebody searched for (the rules of a gift exchange, by the name they know it by). It
is not a second front door: the game is named once, in one band that is the same on every guide and leads to the
landing page. Only the video-call guide says more, because there the game is part of the answer.

The text is the source: change it here and run again, never in the written pages."""
import io
import os

OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'web', 'public')
SITE = 'https://yuleduel.com'

# The one place a guide names the game. The same words on every guide.
BAND_H = 'Rules are fine. Duels are better.'
BAND_P = 'YuleDuel swaps the stealing for secret bids and a duel for every gift. Free, played from your phones, nothing to install.'

PAGES = [
    {
        'file': 'white-elephant.html', 'nav': 'White elephant rules',
        'title': 'White elephant rules: how to play, steals and variations | YuleDuel',
        'desc': 'How to play a white elephant gift exchange: the rules step by step, how stealing works, the common variations and what to agree before the first gift is opened.',
        'h1': 'White elephant rules',
        'lede': 'A white elephant is a gift exchange where everyone brings one wrapped gift and takes turns opening a new one or stealing one already opened. Here is how to play, and what to agree before you start.',
        'rules_h': 'How to play', 'rules_lede': 'The rules most groups use.',
        'rules': [
            ('Bring a gift', 'Everyone brings one wrapped gift and puts it in a pile. Nobody says which is theirs.'),
            ('Draw numbers', 'Everyone draws a number from a hat. The numbers are the order of play.'),
            ('Number one opens', 'Number one picks any gift from the pile and unwraps it where everyone can see.'),
            ('Open or steal', 'Each player after that chooses: unwrap a new gift from the pile, or steal a gift somebody has already opened.'),
            ('If you are stolen from', 'You choose again: steal from somebody else, or unwrap a new gift. You may not steal back the gift just taken from you.'),
            ('A turn ends when a gift is unwrapped', 'A chain of steals goes on until somebody opens a new gift from the pile. Then the next number plays.'),
            ('The last word', 'When the pile is gone, number one may swap their gift with anyone, since they had nothing to steal at the start.'),
        ],
        'extra': [
            ('target', 'Agree these before you start', [
                '<b>A price limit.</b> Everyone spends about the same, or the game is decided at the shop.',
                '<b>How many steals freeze a gift.</b> Three is usual: after the third steal the gift stays where it is.',
                '<b>Three steals or three owners.</b> They are not the same count. Pick one and say it out loud.',
                '<b>How many steals in one turn.</b> Some groups stop a chain after three so a turn cannot go round the whole room.',
                '<b>Whether number one swaps at the end.</b> Most do. Without it, number one has the worst seat.',
            ]),
            ('idea', 'Common variations', [
                '<b>Gifts stay wrapped.</b> Nobody unwraps until the end, so every steal is a guess.',
                '<b>A theme.</b> Something you already own, something handmade, something from one shop.',
                '<b>Left and right.</b> A story is read out and the gifts pass left or right on each "left" and "right" in it.',
                '<b>Dice.</b> A roll decides whether you open, steal or swap.',
            ]),
        ],
        'qa': [
            ('Why is it called a white elephant?', 'A white elephant is a possession that is more trouble than it is worth. The gifts were traditionally things like that: funny, odd or useless.'),
            ('Do the gifts have to be jokes?', 'No. Joke gifts are the tradition, but plenty of groups play with gifts worth having. Say which kind when you invite people, so nobody brings the only joke.'),
            ('How many people do you need?', 'It works from about six. Past twenty the wait between turns gets long, and two circles are better than one.'),
            ('Is it the same as a Yankee swap or Dirty Santa?', 'They are the same family of game under regional names, with small differences in the stealing. See <a href="yankee-swap.html">Yankee swap rules</a> and <a href="dirty-santa.html">how to play Dirty Santa</a>.'),
            ('Can you play it when people are apart?', 'Yes, with some changes. See <a href="virtual-gift-exchange.html">how to run a gift exchange on a video call</a>.'),
        ],
    },
    {
        'file': 'yankee-swap.html', 'nav': 'Yankee swap rules',
        'title': 'Yankee swap rules: how to play and the common variations | YuleDuel',
        'desc': 'Yankee swap rules step by step: drawing numbers, opening and swapping, why number one goes last, the common variations and how it differs from a white elephant.',
        'h1': 'Yankee swap rules',
        'lede': 'A Yankee swap is the New England name for a gift exchange where you open a gift and may then trade it for one somebody else has. Here are the rules, and the variations worth agreeing first.',
        'rules_h': 'How to play', 'rules_lede': 'The version most families play.',
        'rules': [
            ('Bring a gift', 'Everyone brings one wrapped gift at an agreed price and adds it to the pile.'),
            ('Draw numbers', 'Everyone draws a number from a hat. The numbers are the order of play.'),
            ('Number one opens', 'Number one picks a gift from the pile and unwraps it for the room.'),
            ('Open, then swap', 'Number two unwraps a gift and may swap it for number one\'s. Each player after that unwraps a gift, then keeps it or swaps it for any gift already open.'),
            ('The swap is final for that turn', 'The person swapped with keeps what they are handed. The next number plays.'),
            ('Number one goes last', 'When every gift is open, number one may swap with anyone. It is the best number to draw.'),
        ],
        'extra': [
            ('target', 'Agree these before you start', [
                '<b>A price limit.</b> A Yankee swap leans towards gifts people want to keep, so an even spend matters.',
                '<b>Whether a swapped player may swap again.</b> The plain game says no. Many families say yes.',
                '<b>A cap on swaps.</b> If chains are allowed, stop them at three a turn.',
                '<b>Whether a gift can be locked.</b> Some groups lock a gift once it has changed hands three times.',
            ]),
            ('idea', 'Common variations', [
                '<b>Steal before you open.</b> You choose between a wrapped gift and an open one. That is a white elephant under another name.',
                '<b>Swap blind.</b> Gifts stay wrapped until everyone has one, so you trade on the shape and the rattle.',
                '<b>Reverse order at the end.</b> After the last gift, everyone gets one more swap, from the last number back to the first.',
            ]),
        ],
        'qa': [
            ('What is the difference between a Yankee swap and a white elephant?', 'In a Yankee swap you open a gift first and then may swap it. In a white elephant you choose between opening and stealing. Yankee swap gifts tend to be ones people want; white elephant gifts tend to be jokes. See <a href="white-elephant.html">white elephant rules</a>.'),
            ('Why does number one go last?', 'Number one opens with nothing to swap for. The swap at the end makes up for it, and then some.'),
            ('What is a good gift for a Yankee swap?', 'Something most people in the room would be glad to take home: food, a game, something for the kitchen. The fun is in the trading, so a gift nobody wants is a dead turn.'),
            ('Is Dirty Santa the same game?', 'Nearly. Dirty Santa plays up the stealing. See <a href="dirty-santa.html">how to play Dirty Santa</a>.'),
            ('Can you play with people in other homes?', 'Yes. See <a href="virtual-gift-exchange.html">how to run a gift exchange on a video call</a>.'),
        ],
    },
    {
        'file': 'dirty-santa.html', 'nav': 'How to play Dirty Santa',
        'title': 'How to play Dirty Santa: rules, steals and variations | YuleDuel',
        'desc': 'How to play Dirty Santa: the rules step by step, how many times a gift can be stolen, the steal rules people argue about and the variations.',
        'h1': 'How to play Dirty Santa',
        'lede': 'Dirty Santa is a gift exchange where taking somebody else\'s gift is the whole idea. Here are the rules, and the steal rules to settle before anyone opens anything.',
        'rules_h': 'The rules', 'rules_lede': 'As most groups play them.',
        'rules': [
            ('Bring a gift', 'Everyone brings one wrapped gift at an agreed price. Dirty Santa gifts are usually worth stealing.'),
            ('Draw numbers', 'Everyone draws a number. The numbers are the order of play.'),
            ('Number one opens', 'Number one picks a gift from the pile and unwraps it.'),
            ('Steal or open', 'Each player in turn steals an open gift or unwraps a new one.'),
            ('If you are robbed', 'You steal from somebody else or unwrap a new gift. You may not take back the gift just taken from you in the same turn.'),
            ('Three steals and it is dead', 'A gift stolen three times stays with its third thief and is out of play.'),
            ('The last steal', 'When the pile is gone, number one may steal any gift that is not dead.'),
        ],
        'extra': [
            ('target', 'Settle these first', [
                '<b>Three steals or three owners.</b> A gift opened and then stolen twice has had three owners but only two steals. This is the rule people argue about most.',
                '<b>Whether the count carries over.</b> Decide if steals are counted for the whole game or start again each turn. The whole game is usual.',
                '<b>Who keeps count.</b> Name one person. A slip of paper on each gift with a mark for every steal ends the arguments.',
                '<b>A price limit.</b> If one gift is worth twice the others, it is dead in three turns and the game is over early.',
            ]),
            ('idea', 'Common variations', [
                '<b>Two steals, not three.</b> Faster, and kinder to a big group.',
                '<b>No number one bonus.</b> The game ends when the last gift is opened.',
                '<b>Wrapped until the end.</b> Stealing by the look of the parcel alone.',
            ]),
        ],
        'qa': [
            ('How many times can a gift be stolen in Dirty Santa?', 'Three, by the usual rule. After the third steal the gift is dead and stays with whoever holds it.'),
            ('Can you steal a gift straight back?', 'Not in the same turn. Once another gift has been opened, it is fair game again unless it is dead.'),
            ('Why is it called Dirty Santa?', 'For the stealing. The name is most common across the American South.'),
            ('Is Dirty Santa the same as a white elephant?', 'It is the same family of game. A white elephant leans towards joke gifts; Dirty Santa towards gifts worth fighting over. See <a href="white-elephant.html">white elephant rules</a> and <a href="yankee-swap.html">Yankee swap rules</a>.'),
            ('Can you play it on a video call?', 'Yes. See <a href="virtual-gift-exchange.html">how to run a gift exchange on a video call</a>.'),
        ],
    },
    {
        'file': 'virtual-gift-exchange.html', 'nav': 'A gift exchange on a video call',
        'title': 'How to run a virtual gift exchange on Zoom or a video call | YuleDuel',
        'desc': 'How to run a virtual gift exchange, white elephant or Yankee swap on Zoom, Meet or Teams: buying and posting the gifts, keeping track of steals, and what to agree first.',
        'h1': 'How to run a gift exchange on a video call',
        'lede': 'A white elephant or Yankee swap works with family and friends in different homes, as long as you sort out three things first: where the gifts are, who keeps track, and who posts what at the end.',
        'rules_h': 'How it works', 'rules_lede': 'The same game, with a list in place of the pile.',
        'rules': [
            ('Agree a price limit and a date', 'Give people time to buy. Decide now whether gifts are posted afterwards or ordered straight to the winner.'),
            ('Everyone buys a gift and keeps it', 'There is no pile, so each person holds on to the gift they bought, wrapped.'),
            ('Number the gifts', 'One person, the organiser, gives every gift a number and draws the order of play.'),
            ('Open on camera', 'When a gift is chosen, the person who bought it unwraps it on camera for the one who chose it.'),
            ('Steal or swap as usual', 'Play by <a href="white-elephant.html">white elephant</a>, <a href="yankee-swap.html">Yankee swap</a> or <a href="dirty-santa.html">Dirty Santa</a> rules. The organiser updates the list after every move.'),
            ('Post the gifts', 'At the end the organiser reads out who won what, and everyone sends the gift they bought to its winner.'),
        ],
        'extra': [
            ('target', 'What goes wrong, and how to avoid it', [
                '<b>The organiser plays nothing.</b> Keeping the list is a full-time job. Share the screen with the list on it so everyone can check it.',
                '<b>The loudest voice steals first.</b> Take turns strictly by number, and have people say their choice in the chat.',
                '<b>People drift off.</b> Keep the group under about twelve, or the wait between turns is too long for a call.',
                '<b>Addresses.</b> Collect them before the call, and send each person only the one they need.',
                '<b>Postage.</b> Count it in the price limit, or agree that small, light gifts are the rule.',
            ]),
            ('idea', 'Ways to handle the gifts', [
                '<b>Buy, hold, post.</b> The simplest: you post what you bought to whoever ends up with it.',
                '<b>A link, not a parcel.</b> Everyone picks a gift online and shares its page. The winner\'s address goes on the order once the game is over.',
                '<b>Post first.</b> Wrapped gifts are sent to random people beforehand and opened on the call. No stealing is possible, so this is a plain exchange.',
            ]),
        ],
        'game': [
            'The list, the turns and the posting are the hard part of a virtual exchange, and they are what YuleDuel does for you.',
            'Before the start, each player enters the gift they are giving on their own phone or tablet: a name, a line about it and a photo, or a shop\'s link to fill them in. Nobody else sees it. The game deals each player somebody else\'s gift to open, and each one is unwrapped on every screen.',
            'In place of shouting "steal", everyone bids in secret and the top bidder duels for the gift in a game played from the phones. When it is over, each phone says where to send the gift its owner brought.',
            'The host shares one screen on the call, or every home opens it on a screen of its own. <a href="play-anywhere.html#call">How to set up a call</a>.',
        ],
        'qa': [
            ('Does it work on Zoom, Meet or Teams?', 'Yes, on any call where one person can share a screen and everyone can see each other.'),
            ('How long does it take?', 'Longer than in a room, since every gift is shown on camera and the list is updated by hand. Keep the group small and the steal limit low.'),
            ('How do we keep the gifts a surprise?', 'Keep them wrapped until they are chosen, and have the organiser number them without saying whose is whose.'),
            ('What about people in other countries?', 'Posting abroad is slow and costly. The link method works best: the gift is ordered to the winner from a shop in their own country.'),
        ],
    },
]

HEAD = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <meta name="description" content="{desc}">
    <meta name="theme-color" content="#eceef2">
    <meta property="og:title" content="{title}">
    <meta property="og:description" content="{desc}">
    <meta property="og:image" content="https://yuleduel.com/og.png">
    <meta property="og:url" content="{site}/{file}">
    <link rel="canonical" href="{site}/{file}">
    <meta property="og:type" content="article">
    <meta name="twitter:card" content="summary_large_image">
    <link rel="icon" href="icons/favicon-32.png" sizes="32x32" type="image/png">
    <link rel="apple-touch-icon" href="icons/apple-touch-icon.png">
    <link rel="manifest" href="manifest.webmanifest">
    <link rel="stylesheet" href="fonts/fonts.css">
    <link rel="stylesheet" href="pages.css">
</head>
<body>
<header class="pg-bar">
    <div class="pg-bar-in">
        <a class="pg-home" href="/"><img src="ydmark.png" alt="" width="38" height="38"><span class="pg-brand">Yule<span>Duel</span></span></a>
        <nav class="pg-links" aria-label="Site">
            <a href="/#how">How it works</a>
            <a href="/#games">The games</a>
            <a href="/#anywhere">Play anywhere</a>
            <a href="/rules.html">Rules</a>
            <a href="/watch.html">Watch</a>
            <a class="pg-bar-join" href="/join">Join</a>
            <a class="pg-join" href="/host.html">Host a gift exchange</a>
        </nav>
    </div>
</header>

<section class="pg-hero slim" aria-labelledby="top">
    <div class="pg-hero-in">
        <div>
            <p class="pg-guide-kind">Guide</p>
            <h1 class="pg-title" id="top">{h1}</h1>
            <p class="pg-lede">{lede}</p>
        </div>
    </div>
</section>

<main class="pg-wrap pg-guide">
'''
FOOT = '''</main>

<footer class="pg-foot">
    <div class="pg-foot-in">
        <img src="ydmark.png" alt="" width="28" height="28">
        <span>YuleDuel, a party game for gift exchanges.</span>
        <nav aria-label="More">
            <a href="/">Home</a>
            <a href="/join">Join a game</a>
            <a href="rules.html">Rules</a>
            <a href="quick-reference.html">Quick card</a>
            <a href="privacy.html">Privacy</a>
            <a href="/contact.html">Contact</a>
        </nav>
    </div>
</footer>
</body>
</html>
'''


def page(p):
    o = [HEAD.format(site=SITE, **{k: v for k, v in p.items() if isinstance(v, str)})]
    o.append('    <section class="sec" aria-labelledby="rules-h">\n        <div class="sec-head"><img src="art/icons/gift.webp" alt=""><h2 id="rules-h">%s</h2></div>\n        <p class="sec-lede">%s</p>\n        <div class="card">\n            <ol class="steps">\n' % (p['rules_h'], p['rules_lede']))
    o += ['                <li><b>%s</b>%s</li>\n' % s for s in p['rules']]
    o.append('            </ol>\n        </div>\n    </section>\n\n')
    for i, (icon, head, items) in enumerate(p['extra']):
        o.append('    <section class="sec" aria-labelledby="x%d-h">\n        <div class="sec-head"><img src="art/icons/%s.webp" alt=""><h2 id="x%d-h">%s</h2></div>\n        <div class="card">\n            <ul class="ticks">\n' % (i, icon, i, head))
        o += ['                <li>%s</li>\n' % s for s in items]
        o.append('            </ul>\n        </div>\n    </section>\n\n')
    if p.get('game'):
        o.append('    <section class="sec" aria-labelledby="game-h">\n        <div class="sec-head"><img src="art/icons/phone.webp" alt=""><h2 id="game-h">Or let a game keep the list</h2></div>\n        <div class="card">\n')
        o += ['            <p>%s</p>\n' % s for s in p['game']]
        o.append('        </div>\n    </section>\n\n')
    o.append('    <section class="sec" aria-labelledby="qa-h">\n        <div class="sec-head"><img src="art/icons/idea.webp" alt=""><h2 id="qa-h">Questions people ask</h2></div>\n')
    o += ['        <div class="card">\n            <h3>%s</h3>\n            <p>%s</p>\n        </div>\n' % s for s in p['qa']]
    o.append('    </section>\n\n')
    o.append('    <section class="pg-film-next pg-guide-band" aria-labelledby="band-h">\n        <div><h2 id="band-h">%s</h2><p class="pg-guide-band-p">%s</p></div>\n        <p><a class="btn btn-primary" href="/" data-testid="guide-home">See YuleDuel</a></p>\n    </section>\n\n' % (BAND_H, BAND_P))
    others = ''.join('<a href="%s">%s</a>' % (q['file'], q['nav']) for q in PAGES if q is not p)
    o.append('    <nav class="pg-guide-more" aria-label="More guides"><b>More guides</b>%s</nav>\n' % others)
    o.append(FOOT)
    return ''.join(o)


for p in PAGES:
    with io.open(os.path.join(OUT, p['file']), 'w', encoding='utf-8', newline='\n') as f:
        f.write(page(p))
    print('wrote', p['file'])
