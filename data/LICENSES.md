# Where the messages come from

## sms.tsv

SMS Spam Collection by Tiago Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/228/sms+spam+collection). Licence: CC BY 4.0.

## india_sms.csv

The `source` column says where each message came from.

### smishing_imc25 and smishing_imc25_world

Agarwal, Papasavva, Suarez-Tangil and Vasek, "Fishing for Smishing: Understanding SMS Phishing Infrastructure
and Strategies by Mining Public User Reports", IMC 2025, https://doi.org/10.1145/3730567.3764431.
Data: https://github.com/reportsmishing/Smishing-Dataset-IMC25. Licence: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

Changes made: chose English messages as described in `build_india_data.py`, hid remaining personal details, and
removed near-copies. The original authors did not label any message as genuine: the `ham` rows were read and labelled
for this project (`hand_checked_rows.json`), so any labelling mistakes there are ours.

### bank_sms_parser, smsledger, txnparse (genuine messages)

Test messages from these projects, many of them anonymised or made up. Changes made: hid details and removed near-copies.

- https://github.com/harshsingh-io/indian-bank-sms-parser: Copyright (c) 2026 Harsh Singh
- https://github.com/safwanpp/smsledger: Copyright (c) 2026 SETITUP
- https://github.com/akshar2324/txnparse: Copyright (c) 2026 Akshar and txnparse contributors

All three use the MIT License:

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## check_messages.csv

Written by hand for this project.
