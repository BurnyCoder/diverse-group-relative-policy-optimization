At every step the GRPO run printed the first of its 8 completions (50 samples); the DGRPO run printed none. The notebook's exact-match reward counted **4/50** of them correct. A lenient check (the last number in the answer equals the ground truth, the idea behind lm-evaluation-harness's GSM8K `flexible-extract`) counts **41/50**.

**Counted correct (exact match)** (step 22)

- **Question:** Michael has 36 pets. 25% of them are dogs, 50% are cats, and the rest are bunnies. How many bunnies does he have?
- **Ground truth:** `9`
- **Extracted answer:** `9`, ✅ reward 2.0

<details><summary>Full model response</summary>

```text
<reasoning>
To find out how many bunnies Michael has, first calculate the number of dogs and cats, and then subtract those from the total number of pets. 

Given that 25% of his pets are dogs and 50% are cats, the percentage of bunnies is the remainder of the 100% - (25% + 50%). First, we calculate the number of dogs and cats:

- The number of dogs = 25% of 36 = 0.25 * 36
- The number of cats = 50% of 36 = 0.50 * 36

The number of bunnies is then calculated as:

- Number of bunnies = Total pets - Number of dogs - Number of cats

<answer>
Let's calculate the number of dogs and cats first:
- Number of dogs = 0.25 * 36 = 9
- Number of cats = 0.50 * 36 = 18

So, the number of bunnies is:
- Number of bunnies = 36 - 9 - 18 = 9

Therefore, Michael has 9 bunnies.
</answer>
<reasoning>
To find out how many bunnies Michael has, first calculate the number of dogs and cats, and then subtract those from the total number of pets.

Given that 25% of his pets are dogs and 50% are cats, the percentage of bunnies is the remainder of the 100% - (25% + 50%). First, we calculate the number of dogs and cats:

- The number of dogs = 25% of 36 = 0.25 * 36 = 9
- The number of cats = 50% of 36 = 0.50 * 36 = 18

The number of bunnies is then calculated as:

- Number of bunnies = Total pets - Number of dogs - Number of cats
- Number of bunnies = 36 - 9 - 18 = 9

Therefore, Michael has 9 bunnies.
</reasoning>
<answer>9</answer>
```

</details>

**Correct answer, counted wrong (exact match fails, last number matches)** (step 2)

- **Question:** Every hour past noon shadows from a building stretch an extra 5 feet, starting at zero at noon. How long are the shadows from the building 6 hours past noon in inches?
- **Ground truth:** `360`
- **Extracted answer:** `The shadows from the building 6 hours past noon are 360 inches long.`, ❌ reward 0.0

<details><summary>Full model response</summary>

```text
<reasoning>
At noon, the shadows from the building start stretching, gaining 5 feet of length every hour past noon. By 6 hours past noon, shadows would have stretched for 6 hours. Since each hour they stretch an extra 5 feet, for 6 hours, they would have stretched 6 * 5 feet = 30 feet. Since the question asks for the length of the shadows in inches, we convert the 30 feet to inches. Knowing that one foot equals 12 inches, 30 feet * 12 inches/foot = 360 inches.

</reasoning>
<answer>
The shadows from the building 6 hours past noon are 360 inches long. </answer>
```

</details>

**Wrong answer, counted wrong** (step 5)

- **Question:** Barry stands on his head for 10 minutes at a time, but then he must sit for 5 minutes before he can take another turn standing on his head. How many turns can Barry take standing on his head during a single 2-hour period?
- **Ground truth:** `8`
- **Extracted answer:** `Barry can take 8 turns standing on his head during a single 2-hour period.`, ❌ reward 0.0

<details><summary>Full model response</summary>

```text
<reasoning>
Barry's cycle consists of 10 minutes standing on his head followed by 5 minutes resting. This forms a 15-minute cycle (10 + 5). We need to determine how many complete 15-minute cycles can fit into a 2-hour (120-minute) period. We can find how many of these cycles can occur during the 2-hour session by dividing the total time by the length of one cycle. 

\[
\text{Number of cycles} = \frac{\text{Total time available (in minutes)}}{\text{Duration of one cycle (in minutes)}}
\]
\[
\text{Number of cycles} = \frac{120 \text{ minutes}}{15 \text{ minutes/cycle}}
\]
\[
\text{Number of cycles} = 8
\]
Since a complete cycle of 10 minutes standing and 5 minutes resting indicates one turn standing on his head, Barry gets 8 turns standing on his head during a 2-hour period.

</reasoning>

<answer>
Barry can take 8 turns standing on his head during a single 2-hour period. </answer>
```

</details>

<details><summary>All logged samples</summary>

| Step | Ground truth | Extracted answer (truncated) | Exact match | Last-number match |
|---|---|---|---|---|
| 1 | 584 | First, calculating the total omelets based on ticket sales and given … | ❌ | ✅ |
| 2 | 360 | The shadows from the building 6 hours past noon are 360 inches long. | ❌ | ✅ |
| 3 | 4 | The calculation is 20 - 16 = 4 washers. Therefore, there will be 4 wa… | ❌ | ✅ |
| 4 | 30 | Kendra received $30$ in change after her purchases. | ❌ | ✅ |
| 5 | 8 | Barry can take 8 turns standing on his head during a single 2-hour pe… | ❌ | ❌ |
| 6 | 130 | $130 | ❌ | ✅ |
| 7 | 25 | The length of the tails in the third generation is 25 cm. | ❌ | ✅ |
| 8 | 96 | <reasoning> Let's break down the problem step by step. We know that M… | ❌ | ✅ |
| 9 | 10 | Purple Valley has 10 skirts. | ❌ | ✅ |
| 10 | 25 | Jimmy will get $25 in change. | ❌ | ✅ |
| 11 | 600 | 600 cats remained on the island after the rescue mission. | ❌ | ✅ |
| 12 | 14 | Ines had $14 left after purchasing the peaches. | ❌ | ✅ |
| 13 | 30 | The amount that goes to the contingency fund is $30. | ❌ | ✅ |
| 14 | 450 | Overall, Grant and Kelvin have 450 vacations and classes together: \[… | ❌ | ✅ |
| 15 | 216 | First, calculate the number of red balls: \[ \frac{1}{4} \times 360 =… | ❌ | ✅ |
| 16 | 7 | Julie bought a total of 7 pounds of lettuce. | ❌ | ✅ |
| 17 | 36 | 10 × $4 for the ice cream = $40 4 × $1 for the frozen yogurt = $4 Dif… | ❌ | ✅ |
| 18 | 40 | $40 | ❌ | ✅ |
| 19 | 260 | Fern pays a total of $260. | ❌ | ✅ |
| 20 | 5950 | They made a profit of $5950. | ❌ | ✅ |
| 21 | 24 | 24 rotten apples in the orchard did not smell. | ❌ | ✅ |
| 22 | 9 | 9 | ✅ | ✅ |
| 23 | 1500 | Johnny makes $550 in a week. | ❌ | ❌ |
| 24 | 65 | Giselle now has 65 doves. | ❌ | ✅ |
| 25 | 6 | John paid a total of $6.0. | ❌ | ✅ |
| 26 | 26 | 26 | ✅ | ✅ |
| 27 | 3982 | Based on the calculation, the future value of Joseph's investment aft… | ❌ | ❌ |
| 28 | 3 | 2 | ❌ | ❌ |
| 29 | 5 | 5 kids were on both the tubing and rafting excursions. | ❌ | ✅ |
| 30 | 245 | 205 | ❌ | ❌ |
| 31 | 160 | Total pages in the stack of books: \[ 12\ \text{inches} \times 80\ \t… | ❌ | ✅ |
| 32 | 100 | The fox would make a distance of 100 kilometers in 120 minutes. | ❌ | ❌ |
| 33 | 1500 | 1500 | ✅ | ✅ |
| 34 | 9 | The total amount John pays is 15 cans * $0.60/can = $9.00. | ❌ | ✅ |
| 35 | 9 | Cristine has 9 lemons left. | ❌ | ✅ |
| 36 | 16 | 16 throwing stars | ❌ | ✅ |
| 37 | 407 | Remi drinks a total of 355 ounces of water in 7 days considering his … | ❌ | ❌ |
| 38 | 2 | 2 hours | ❌ | ✅ |
| 39 | 20 | Geoffrey has €90 left after his purchase. | ❌ | ❌ |
| 40 | 4 | 5 + 8 + 7 = 20 Therefore, \( x = 24 - 20 = 4 \). The number of studen… | ❌ | ✅ |
| 41 | 1 | TreShawn's mom needs to order 1 pizza. | ❌ | ✅ |
| 42 | 9 | 9 minutes | ❌ | ✅ |
| 43 | 10 | 10 | ✅ | ✅ |
| 44 | 20 | First, we calculate the number of artichokes Hakeem can buy: \[ \text… | ❌ | ✅ |
| 45 | 700 | The salad dressing weighs 700 grams. | ❌ | ✅ |
| 46 | 300 | Jenny makes a profit of $300.00 after factoring in expenses. | ❌ | ✅ |
| 47 | 10 | With the new budget, they can buy 10 softballs. | ❌ | ✅ |
| 48 | 75 | 83 | ❌ | ❌ |
| 49 | 3 | Macey needs to save for 3 more weeks to buy the shirt. | ❌ | ✅ |
| 50 | 12 | The total amount of money received is $12.00. | ❌ | ✅ |

</details>
