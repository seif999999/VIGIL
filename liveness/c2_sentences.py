"""English C2 sentence pools and word error scoring."""

import re


ENROLLMENT = (
    'My voice is my password for this system.',
    'Today is a good day to start something new.',
    'I am registering my voice for secure access.',
    'I use this system to access my personal space.',
    'Clear speech helps the computer understand me.',
    'I will read these sentences in my normal voice.',
)
CHALLENGES = (
    'The morning train was late because of the heavy rain.',
    'Please remember to close the windows before you leave.',
    'We finished the work before everyone went home.',
    'My brother cooked dinner in the kitchen last night.',
    'She bought fresh bread and cheese from the local market.',
    'The old man was reading a long letter at home.',
    'She opened the window and looked at the sky.',
    'He parked the car near the entrance of the building.',
    'The meeting was moved to the large room near the office.',
    'A cup of coffee helps me focus in the morning.',
    'The baby was sleeping in the small bed.',
    'My father drinks tea with milk every morning.',
    'The red car was parked under a big tree.',
    'We watched a funny movie at home with the family.',
    'The black cat jumped on the kitchen table.',
    'He sent a message to his mother yesterday.',
    'I usually read the news before I start working.',
    'The airport was crowded at the start of the holiday.',
    'The water in the lake was very cold.',
    'He checked the lights before he closed the shop.',
    'Fresh water is important for a healthy life.',
    'The concert will begin as soon as everyone is seated.',
    'She left me a note on the table.',
    'Many people were waiting at the train station.',
    'The little girl was singing a happy song.',
    'The teacher showed us how to fold the paper.',
    'Winter evenings are perfect for reading a good book.',
    'The young man was running in the park.',
    'The front gate was open when we got home.',
    'The cold wind was blowing over the city.',
)


def normalize(text):
    # Spike targets contain no digits. Handle ordinary digit tokens consistently.
    words = ('zero one two three four five six seven eight nine ten eleven '
             'twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen').split()
    def number(match):
        n = int(match.group())
        if n < 20:
            return words[n]
        if n < 100:
            return ('twenty thirty forty fifty sixty seventy eighty ninety'.split()[n // 10 - 2]
                    + (' ' + words[n % 10] if n % 10 else ''))
        return ' '.join(words[int(d)] for d in str(n))
    return re.findall(r'[a-z]+', re.sub(r'\d+', number, text.lower()))


def word_errors(reference, hypothesis):
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError('Empty reference')
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        new = [i]
        for j, b in enumerate(hyp, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1]


def wer(reference, hypothesis):
    return word_errors(reference, hypothesis) / len(normalize(reference))
