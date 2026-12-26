"""Write the demo examples. Every text comes from a held-out test split (never seen in training).

They are chosen by hand: the source tweets and news include abuse and politics, which do not belong in a demo.
They are clear-cut cases, so they do not show typical accuracy. See the metrics.json files for that.
"""
import json
from pathlib import Path

M = Path("models")
DIRS = {"hinglish": M, "en": M / "en", "hi": M / "hi"}

# For each language: two kinds of text, each with human and AI examples.
KINDS = {"hinglish": ("tweet", "chat"), "en": ("tweet", "chat"), "hi": ("news", "review")}
HUMAN = {
    "hinglish": [
        ["Good Morning sagi akka and priya Happy Morning Happy Sunday ADV H",
         "Tatkal to hum kya book karte Website to GolGol ghumna hi band nahi kiya IRCTC Sir",
         "Maine Nahi dekhi... but in raaz everything is superb... Song best the Sabhi Horror b Shandar tha"],
        ["mere baare me kuch bhi jhoot bologe to q baat karu",
         "arey to block krdena mujhse dikkat lge to",
         "achha han isme sirf msg send ho sakte"],
    ],
    "en": [
        ["Find us at Arrington this Saturday 11/3 at 5pm... Bring a picnic... a blanket... and cozy up with some Wine and Jazz",
         "Everton FC transfer rumours: Blues to make January move for Arsenal man, Moyes' Premier League.."],
        ["I'm really going to miss you.Take care of yourself.",
         "Things are going fairly well. How about you?"],
    ],
    "hi": [
        ["इसमें ये भी कहा गया, अभियान को पूरा करने के लिए तय की समयसीमा जो कि अक्टूबर तक इसे पूरा किया जाना है काफी चुनौतीपूर्ण है."],
        ["उन्होंने जिस सादगी ईमानदारी और गहराई से इस कहानी को दिखाया है वो काबिल ए तारीफ है। फिल्म की रफ्तार एक पल के लिए भी ढीली नहीं पड़ती और हर सीन दिल से जुड़ता है।",
         "लाइव हिन्दुस्तान मोना सिंह ने टीवी से अपने करियर की शुरुआत की थी और आज वह ना सिर्फ बड़े पर्दे पर बल्कि ओटीटी पर भी कमाल कर रही हैं।"],
    ],
}
AI = {
    "hinglish": [
        ["Main kuchh bhi kar sakta hoon lekin meri maa kaha hai meri zindagi ki sabse badi zaroorat hai ek acchi biwi",
         "Yeh tweet dekh ke pata chala ki koi bhi game mein, consistency important hai. Don't give up!",
         "Sab kuch theek karta hai lekin ek baat sach hai apke fans ka pyaar sach hai"],
        ["th kya kr liya? thk thk thk",
         "koi bhi main karta hoon lekin main khaas hoon",
         "yeh toh tumhare life ka ek aisa phase h"],
    ],
    "en": [
        ["just realized my cat's been watching me for years and it's kinda unsettling",
         "Found the BEST thrift store haul today! Seriously, so many gems."],
        ["Almost there! He's coming, don't move.",
         "Friday morning works for me, totally!"],
    ],
    "hi": [
        ["एक गाँव की युवा महिला ने आज अपने गाँव में ही एक स्वयं सहायता समूह शुरू किया है, जिसका उद्देश्य महिला सशक्तिकरण के माध्यम से आर्थिक स्वतंत्रता प्राप्त करना है।"],
        ["'अभिनय' के क्षेत्र में यह चलचित्र एक उत्कृष्ट उदाहरण प्रस्तुत करता है। मुख्य भूमिका में अभिनेता ने अपने पात्र के आंतरिक द्वंद्व को इतनी सूक्ष्मता से चित्रित किया है कि दर्शक उसकी पीड़ा से सहज ही जुड़ जाते हैं।",
         "सिनेमाटोग्राफी अत्यंत आकर्षक है, जिसमें हर फ्रेम एक चित्र की तरह सजकर सामने आता है। प्रकाश और रंगों का संतुलन माहौल को और भी सजीव बनाता है।"],
    ],
}
MORE_AI = {
    "hinglish": [
        "Kisi bhi prayaas ki koshish karein aur kisi bhi tanav par chhod dein, tumhara sapna sach ho jayega aur mujhe bhi aapki safalta ka khushi mehsoos hogi.",
        "Tumhari khushi mere liye sab ka mukhya hai, main har pal tumhare liye sochta rehta, aapke liye sab kuch kar sakta hu",
        "Har din pehli baar kyu dhoondhate hain log meri pasandida profile pe toh kabhi log meri vajahon ko samajhte nhi",
        "Kabhi kabhi maine socha ki har rasta hi badla avsar hai, lekin jahan se tum aaye woh kuch bhi nahi hai, kya isse suna hai?",
        "Mujhe lagta hai ki parivahan vibhag ko ek simple app banaiye jismein aap sabhi data ek jagah par ho",
        "Main bhi aisa hi socha tha, lekin toh sahi nahi kyu kiye, ab aaj se nahi.",
    ],
    "en": [
        "I got 2 tickets to Leonard Cohen! Anyone wanna grab them with me? Face value is around $300.",
        "Okay, seriously, a snow goose migration... I'm in. Let's do this Saturday!",
        "My brain is fried. Need a serious escape. Mount Snowdon here I come! Let's go, tiny mountain, let's go!",
        "Two days until NE Fitness Weekend! Seriously hyped for this, check-in starts Friday at 4pm - don't be late!",
        "Netflix renewal is delayed, fingers crossed it's not a rerun",
        "Could be, honestly. Worth a look, I reckon.",
    ],
    "hi": [
        "खबर है कि नई व्यवस्था में समय से पहले एक्जिट लेने वाले लाभार्थियों को अधिकतर योगदान वापस मिलने की संभावना है, हालांकि पूर्ण पेंशन लाभ का त्याग करना पड़ सकता है।",
        "कथानक की संरचना अत्यंत संयमित है—कोई अचानक मोड़, कोई जबरदस्त ट्विस्ट नहीं; पर यही संयम इसे एक अद्वितीय वास्तविकता का रूप देता है। घटनाएँ एक-दूसरे से स्वाभाविक रूप से जुड़ी हैं, जैसे कि जीवन के प्रवाह में छोटे-छोटे क्षणों का संगम।",
        "निर्देशन की बात करें तो निर्देशक ने इस कठिन विषय को बड़ी सरलता और प्रौढ़ता के साथ चित्रित किया है। उन्होंने इन पात्रों के भावनात्मक आयामों को गहराई से उजागर किया, जिसकी वजह से फिल्म कहीं भी कृत्रिम या ओवरड्रामैटिक नहीं लगती।",
        "अभिनय की दुनिया में यह फिल्म एक अद्वितीय उदाहरण है, जहाँ प्रत्येक कलाकार ने अपने पात्र को जीवंत करने के लिए शारीरिक भाषा को अपना मुख्य साधन बनाया है।",
    ],
}


def check(lang):
    """Confirm the labels. The Hindi and English splits are not in the repo, so train.py must have been run for those."""
    path = DIRS[lang] / "test_split.json"
    if not path.exists():
        print(f"{lang}: no test_split.json, labels not checked")
        return
    test = json.loads(path.read_text(encoding="utf-8"))["test"]
    for texts, y in ((sum(HUMAN[lang], []), 0), (sum(AI[lang], []) + MORE_AI[lang], 1)):
        for t in texts:   # an example may be one or two sentences of a longer passage
            assert any(r["label"] == y and t in r["text"] for r in test), (lang, y, t)


def end(text):
    return text if text[-1] in ".!?।" else text + "."


def main():
    ex = {"detect": {}, "ai_samples": {}, "batch_sample": []}
    for lang, kinds in KINDS.items():
        check(lang)
        human, ai = HUMAN[lang], AI[lang]
        shown = [x for i, kind in enumerate(kinds) for x in (
            {"title": f"Human {kind}", "text": human[i][min(1, len(human[i]) - 1)] if lang == "hinglish" else human[i][0]},
            {"title": f"AI {kind}", "text": ai[i][1] if lang == "hinglish" else ai[i][0]})]
        # The mixed text uses other examples than the ones above wherever there are enough.
        a, b = (0, 0) if lang == "hinglish" else (-1, -1)
        mixed = " ".join(end(t) for t in (human[0][a], ai[0][a], ai[1][b], human[1][b]))
        ex["detect"][lang] = shown + [{"title": "Mixed: human + AI", "text": mixed}]
        ex["ai_samples"][lang] = ai[0][-2:] + MORE_AI[lang]
        ex["batch_sample"] += [t for i in (0, 1) for t in human[i] + ai[i]]
    with open(M / "examples.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(ex, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
