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
    'Our team finished the project two days ahead of schedule.',
    'The library opens at nine and closes at six.',
    'She bought fresh bread and cheese from the local market.',
    'The weather forecast says tomorrow will be sunny and warm.',
    'Students should submit their reports by the end of the week.',
    'He parked the car near the entrance of the building.',
    'The meeting was moved to the large room near the office.',
    'A cup of coffee helps me focus in the morning.',
    'The museum has a new exhibition about ancient history.',
    'Please turn off your phone during the presentation.',
    'The children played football in the park after school.',
    'We need more chairs for the guests in the hall.',
    'The doctor advised him to walk for thirty minutes daily.',
    'The new bridge connects both sides of the river.',
    'I usually read the news before I start working.',
    'The airport was crowded at the start of the holiday.',
    'Our friends planted orange trees in their garden.',
    'The engineer checked every cable before starting the machine.',
    'Fresh water is important for a healthy life.',
    'The concert will begin as soon as everyone is seated.',
    'She sent the documents by email this afternoon.',
    'The restaurant on the corner serves excellent soup.',
    'Robots can help people with many daily tasks.',
    'The professor explained the experiment step by step.',
    'Winter evenings are perfect for reading a good book.',
    'The bus stops in front of the university every ten minutes.',
    'Security cameras were installed at every entrance.',
    'The results of the study will be published next month.',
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


def wer(reference, hypothesis):
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError('Empty reference')
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        new = [i]
        for j, b in enumerate(hyp, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1] / len(ref)
