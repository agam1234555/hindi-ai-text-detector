"""Write the demo examples. Every text comes from the held-out test split (never seen in training).

They are chosen by hand: the source tweets include abuse and politics, which do not belong in a demo.
They are clear-cut cases, so they do not show typical accuracy. See models/metrics.json for that.
"""
import json
from pathlib import Path

M = Path("models")
test = json.load(open(M / "test_split.json", encoding="utf-8"))["test"]
label = {r["text"]: r["label"] for r in test}

human_tweets = [
    "Good Morning sagi akka and priya Happy Morning Happy Sunday ADV H",
    "Tatkal to hum kya book karte Website to GolGol ghumna hi band nahi kiya IRCTC Sir",
    "Maine Nahi dekhi... but in raaz everything is superb... Song best the Sabhi Horror b Shandar tha",
]
ai_tweets = [
    "Main kuchh bhi kar sakta hoon lekin meri maa kaha hai meri zindagi ki sabse badi zaroorat hai ek acchi biwi",
    "Yeh tweet dekh ke pata chala ki koi bhi game mein, consistency important hai. Don't give up!",
    "Sab kuch theek karta hai lekin ek baat sach hai apke fans ka pyaar sach hai",
]
human_chats = [
    "mere baare me kuch bhi jhoot bologe to q baat karu",
    "arey to block krdena mujhse dikkat lge to",
    "achha han isme sirf msg send ho sakte",
]
ai_chats = [
    "th kya kr liya? thk thk thk",
    "koi bhi main karta hoon lekin main khaas hoon",
    "yeh toh tumhare life ka ek aisa phase h",
]
ai_samples = [
    ai_tweets[1],
    ai_tweets[2],
    "Kisi bhi prayaas ki koshish karein aur kisi bhi tanav par chhod dein, tumhara sapna sach ho jayega aur mujhe bhi aapki safalta ka khushi mehsoos hogi.",
    "Tumhari khushi mere liye sab ka mukhya hai, main har pal tumhare liye sochta rehta, aapke liye sab kuch kar sakta hu",
    "Har din pehli baar kyu dhoondhate hain log meri pasandida profile pe toh kabhi log meri vajahon ko samajhte nhi",
    "Kabhi kabhi maine socha ki har rasta hi badla avsar hai, lekin jahan se tum aaye woh kuch bhi nahi hai, kya isse suna hai?",
    "Mujhe lagta hai ki parivahan vibhag ko ek simple app banaiye jismein aap sabhi data ek jagah par ho",
    "Main bhi aisa hi socha tha, lekin toh sahi nahi kyu kiye, ab aaj se nahi.",
]

assert all(label[t] == 0 for t in human_tweets + human_chats)
assert all(label[t] == 1 for t in ai_tweets + ai_chats + ai_samples)

mixed = " ".join([human_tweets[0] + ".", ai_tweets[0], ai_chats[0], human_chats[0] + "."])
ex = {
    "detect": [
        {"title": "Human tweet", "text": human_tweets[1]},
        {"title": "AI tweet", "text": ai_tweets[1]},
        {"title": "Human chat", "text": human_chats[1]},
        {"title": "AI chat", "text": ai_chats[1]},
        {"title": "Mixed: human + AI", "text": mixed},
    ],
    "ai_samples": ai_samples,
    "batch_sample": human_tweets + ai_tweets + human_chats + ai_chats,
}
with open(M / "examples.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(ex, f, ensure_ascii=False, indent=2)
