# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Crossed contexts, revision 2 (proposal §6, draft).

crossed_v1 failed its first blind pass on register: every slang-sense row read
casual and every ill / temperature row neutral, so register alone separated
each crossed pair. Kept unchanged as an audit (crossed_v1.py and
crossed_review_v1_claude.jsonl). This revision rewrites both sides of every
pair in matching conversational style (contractions, shared fillers on both
sides, no sense-specific markers) under new family ids (sick/yNN, cool/yNN).

Gate (dot): a family counts only if both blind passes read all four sentences
as intended and natural, and agree that the four masked contexts share one
register; full-sentence register is reported separately.
"""

from __future__ import annotations

import crossed_v1 as V1

TARGETS = V1.TARGETS
PREFIX = "y"

_TOPICS = {
    "sick": [
        ("surf", "no joke, the waves were sick today, best surf all year.",
         "no joke, the waves were so big today i got sick on the paddle out."),
        ("concert", "that concert was sick, the light show totally blew us away.",
         "i was sick at that concert, so i missed like half the set."),
        ("boat", "the boat ride past the cliffs was sick, we even saw seals lol.",
         "the boat ride was so choppy that half of us got sick lol."),
        ("coaster", "the new coaster's sick, it literally drops straight down.",
         "the new coaster spins so much my brother literally got sick."),
        ("burger", "the burger at that food truck is sick, get the spicy one.",
         "the burger from that food truck made me sick all night, don't get the spicy one."),
        ("game", "the boss fight in this new game is sick, you gotta try it.",
         "the motion blur in this new game makes me sick after like ten minutes."),
        ("car", "your new car's sick, the paint looks unreal.",
         "your back seat always makes me sick on long drives, it's unreal."),
        ("party", "the party last night was sick, the music never stopped.",
         "i was sick at the party last night, so i bailed early."),
        ("bus", "the bus ride through the mountains was sick, the views were unreal.",
         "the bus ride through the mountains was so twisty i got sick halfway up."),
        ("camping", "the camping trip was sick, we saw the northern lights!",
         "i got sick on the camping trip from the lake water, so that was fun."),
        ("fireworks", "the fireworks were sick, the whole sky lit up.",
         "the smoke from the fireworks made my little sister sick, poor kid."),
        ("tacos", "the tacos at that stand by the station are sick, trust me.",
         "the tacos at that stand by the station made the whole team sick, trust me."),
        ("ski", "the fresh powder on the back run was sick today.",
         "i was way too sick to ski the back run today."),
        ("film", "the chase scene in that film was sick, i'm watching it again.",
         "the shaky camera in that film made me sick, i'm not watching it again."),
        ("trail", "the downhill trail behind the school is sick, you've gotta ride it.",
         "i got sick halfway up the trail behind the school and had to walk back."),
        ("drummer", "his drum solo was sick, the crowd went nuts.",
         "the drummer was sick but still played the whole show, respect."),
        ("hotel", "the pool at our hotel was sick, it had this huge slide.",
         "something in our hotel pool made the kids sick, so no more swimming."),
        ("plane", "the view of the glacier from the plane was sick.",
         "that bumpy landing made me sick on the plane, not gonna lie."),
        ("festival", "the festival lineup this year is sick, i'm so in.",
         "half our crew got sick at the festival from the heat, it was a mess."),
        ("tattoo", "your new tattoo looks sick, the shading's perfect.",
         "i felt sick watching the needle during my first tattoo, honestly."),
        ("haircut", "your haircut's sick, it really suits you.",
         "my barber was sick, so i had to skip my haircut this week."),
        ("phone", "the camera on your new phone is sick, look at this shot.",
         "reading on my phone in the car makes me sick every time."),
        ("dunk", "that dunk in the last minute was sick, did you see it?",
         "our point guard was sick and missed the last game, did you hear?"),
        ("wedding", "your dance at the wedding was sick, everyone loved it.",
         "i felt sick after all that spinning on the dance floor at the wedding."),
        ("zipline", "the zip line over the canyon was sick, we went twice.",
         "the zip line over the canyon made my cousin sick, so we only went once."),
        ("ferry", "the ferry to the island was sick, dolphins followed us the whole way.",
         "the ferry to the island rocked so much i got sick the whole way."),
        ("riff", "the guitar riff in the chorus is sick, play it again.",
         "the guitarist was sick, so they skipped the song with the big riff."),
        ("snowboard", "her backflip on the snowboard was sick, i got it on video.",
         "she was sick all week and missed the snowboard trip, so no video."),
        ("roadtrip", "the road trip along the coast was sick, we stopped at every beach.",
         "i got sick on the road trip along the coast from reading in the back."),
        ("waterpark", "the slides at the water park are sick, the tall one's the best.",
         "the kids got sick from the hot dogs at the water park, so we left early."),
        ("bonfire", "the bonfire on the beach last night was sick.",
         "the smoke from the beach bonfire last night made me sick."),
        ("sushi", "the sushi at that new place is sick, we're going back.",
         "the sushi at that new place made my dad sick, we're not going back."),
        ("drone", "your drone video of the waterfall is sick.",
         "watching your drone video spin around like that made me sick."),
        ("cruise", "the stop in the islands on our cruise was sick.",
         "a stomach bug went around and half the people on our cruise got sick."),
        ("racing", "the lap he drove in the final was sick, total record.",
         "he was sick during the final and drove super slow."),
        ("climbing", "the new climbing wall at the gym is sick, it's so tall.",
         "i was sick, so i skipped the climbing wall at the gym."),
        ("lasertag", "laser tag at the mall was sick, we have to go back.",
         "the strobe lights at laser tag made me sick, i had to sit out."),
        ("parkour", "his parkour run across the rooftops was sick.",
         "he got sick after his parkour run in the heat."),
        ("museum", "the dinosaur hall at the museum is sick, you'll love it.",
         "my friend got sick on our class trip to the museum and had to go home."),
        ("vr", "the vr racing game at the expo was sick, i played it three times.",
         "the vr headset at the expo made me sick after three minutes."),
        ("milkshake", "the milkshake at that diner is sick, get the chocolate.",
         "the milkshake at that diner made me sick, skip the chocolate."),
        ("beatbox", "his beatboxing in the cafeteria was sick, everybody crowded around.",
         "he was too sick to beatbox in the cafeteria today."),
        ("spin", "the playlist at spin class was sick today.",
         "i felt sick halfway through spin class today."),
        ("dirtbike", "the jump he hit on his dirt bike was sick.",
         "the exhaust from his dirt bike made me sick."),
        ("karaoke", "your karaoke song last night was sick, you killed it.",
         "i was sick, so i skipped karaoke last night, sounds like i missed out."),
        ("hotsauce", "this hot sauce is sick, i put it on everything.",
         "this hot sauce made me sick for a whole day, i'm done with it."),
        ("trampoline", "the flips you did on the trampoline were sick.",
         "bouncing on the trampoline right after lunch made me sick."),
        ("bowling", "that last strike at the bowling alley was sick.",
         "the greasy fries at the bowling alley made me sick."),
    ],
    "cool": [
        ("lake", "the lake was pretty cool this morning, so we didn't stay in long.",
         "the lake trip was so cool, we saw a moose right on the shore."),
        ("basement", "the basement stays cool all summer, so we just sleep down there.",
         "the basement den your uncle built is so cool, it's got a projector."),
        ("museum", "it's cool inside the museum, so i kept my hoodie on.",
         "the robot exhibit at the museum was so cool, you gotta see it."),
        ("cave", "once you're past the entrance, the cave air's cool on your arms.",
         "the cave tour was so cool, the guide showed us glowing worms."),
        ("patio", "the patio gets cool after sunset, so grab a sweater.",
         "the lights you hung on the patio look so cool."),
        ("beach", "at the beach the wind got cool by like four o'clock.",
         "the sandcastle the kids built at the beach was so cool."),
        ("car", "the car's nice and cool now that i ran the fan for a bit.",
         "your new car's so cool, i love the color."),
        ("garden", "the shade under the oak in your garden stays cool even at noon.",
         "the tire swing in your garden is so cool."),
        ("juice", "put the juice in the fridge so it stays cool, okay?",
         "the juice bar downtown is so cool, they make everything fresh."),
        ("library", "the library's always cool, even in july.",
         "the new library's got a cool reading nook shaped like a whale."),
        ("bedroom", "my bedroom gets cool at night if i leave the window open.",
         "your bedroom's so cool, i love the posters."),
        ("hilltop", "it was cool up on the hilltop, so we zipped up our jackets.",
         "the picnic up on the hilltop was so cool, we watched the balloons go up."),
        ("river", "the river was cool, so soaking our feet felt amazing after the hike.",
         "the rafting trip down the river was so cool."),
        ("rain", "after the rain the air felt cool and fresh.",
         "the rain jacket you found is so cool, it folds into its own pocket."),
        ("walk", "it was kinda cool on my walk to school this morning.",
         "the shortcut you showed me on the walk to school is so cool."),
        ("stadium", "the stadium got cool once the sun dropped behind the stands.",
         "the stadium tour was so cool, we got to stand right on the field."),
        ("bench", "the metal bench felt cool against my legs.",
         "the bench your grandpa carved is so cool."),
        ("ferry", "the ferry deck was cool and windy on the way out.",
         "the ferry ride under the big bridge was so cool."),
        ("cabin", "the cabin was cool when we got there, so we lit the stove.",
         "the cabin's got a cool secret ladder up to the loft."),
        ("lemonade", "a glass of cool lemonade really hit the spot after mowing.",
         "the lemonade stand the kids made is so cool, it's got a sign and a bell."),
        ("ocean", "the ocean was cool for june, but we swam anyway.",
         "that ocean documentary was so cool, they filmed a giant squid."),
        ("train", "the train car was cool 'cause the air was blasting.",
         "the old steam train was so cool, the whistle was huge."),
        ("subway", "the subway platform felt cool after the hot street.",
         "the subway map you drew is so cool."),
        ("shower", "i took a cool shower after my run.",
         "the rain shower head you put in is so cool."),
        ("bottle", "my steel bottle kept the water cool all day.",
         "the bottle with your name engraved on it is so cool."),
        ("sunrise", "it was still cool at sunrise when we started paddling.",
         "the sunrise paddle was so cool, the water turned pink."),
        ("pillow", "just flip your pillow over to the cool side.",
         "the pillow fort you built in the living room is so cool."),
        ("grass", "the grass felt cool under our bare feet.",
         "the maze they cut into the grass at the farm was so cool."),
        ("aquarium", "it's cool and dark inside the aquarium.",
         "the shark tunnel at the aquarium was so cool."),
        ("field", "the wind across the field was cool and steady.",
         "the dragon kite you flew over the field was so cool."),
        ("waterfall", "the mist off the waterfall felt cool on our faces.",
         "the hidden path behind the waterfall was so cool."),
        ("cafe", "the cafe was cool inside, a nice break from the heat.",
         "the cafe's got a cool wall covered in old records."),
        ("tunnel", "it was cool in the tunnel under the hill.",
         "the tunnel slide at the playground is so cool."),
        ("bikeride", "the night air was cool on the bike ride home.",
         "the glowing lights on your bike were so cool on the ride home."),
        ("lab", "keep the samples cool on the bench till class starts.",
         "the science lab's got a cool robot arm that sorts beads."),
        ("barn", "the barn stays cool in the afternoon.",
         "the barn dance at the farm was so cool."),
        ("sand", "by evening the sand felt cool under our towels.",
         "the sand sculpture contest was so cool."),
        ("cloudy", "it's a cool, cloudy day, perfect for raking leaves.",
         "that cloud over the park shaped like a whale was so cool."),
        ("oldhouse", "the thick stone walls keep the old house cool.",
         "the old house has a cool hidden staircase."),
        ("towel", "a cool towel on my neck really helped after the game.",
         "the towel trick you did after the game was so cool."),
        ("bus", "the bus was cool thanks to the air conditioning.",
         "the double decker bus tour was so cool."),
        ("orchard", "it was cool under the trees in the orchard.",
         "the corn maze next to the orchard was so cool, we got lost twice."),
        ("lobby", "the hotel lobby was cool and quiet.",
         "the hotel lobby had this cool waterfall wall."),
        ("rockpool", "the rock pools were cool and clear at low tide.",
         "the crabs in the rock pools were so cool."),
        ("planetarium", "the planetarium was cool and dark when we sat down.",
         "the planetarium show was so cool."),
        ("garage", "the underground garage stayed cool all afternoon.",
         "the underground garage has a cool mural of the whole city."),
        ("porchswing", "the evening breeze on the porch swing was cool.",
         "the porch swing your neighbor made is so cool."),
        ("tent", "the air in the shade tent at the fair felt cool.",
         "the light-up tent at the fair was so cool."),
    ],
}


def sentences():
    return V1.sentences(_TOPICS, PREFIX)


def pairs():
    return V1.pairs(sentences())


def quads():
    return V1.quads(sentences())


def check():
    """crossed_v1's design checks. crossed_v1 was only blind-reviewed, never
    scored, so a v2 sentence may repeat a v1 one; every v2 sentence is
    reviewed again under its v2 family id."""
    s2 = sentences()
    out = V1.check(s2)
    v1_text = {s.text for s in V1.sentences()}
    out["unchanged_from_v1"] = sum(s.text in v1_text for s in s2)
    return out


def digest():
    return V1.digest(sentences())
