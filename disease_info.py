"""Short, plain-language explanations of the four classes (English / Arabic), with sources.

Educational information only — no treatment or medication advice. Keys match the model's class names.
Each entry: name, what, xray (typical chest X-ray appearance), symptoms (list), doctor (when to see a doctor),
sources (keys into SOURCES).
"""

SOURCES = {
    "who_covid": ("WHO — Coronavirus disease (COVID-19) fact sheet",
                  "https://www.who.int/news-room/fact-sheets/detail/coronavirus-disease-(covid-19)"),
    "cdc_covid": ("CDC — Symptoms of COVID-19",
                  "https://www.cdc.gov/covid/signs-symptoms/index.html"),
    "mlp_covid": ("MedlinePlus — COVID-19 (Coronavirus Disease 2019)",
                  "https://medlineplus.gov/covid19coronavirusdisease2019.html"),
    "rp_covid": ("Radiopaedia — COVID-19",
                 "https://radiopaedia.org/articles/covid-19-4"),
    "mlp_viral": ("MedlinePlus — Viral pneumonia",
                  "https://medlineplus.gov/ency/article/000073.htm"),
    "mlp_pneumonia": ("MedlinePlus — Pneumonia",
                      "https://medlineplus.gov/pneumonia.html"),
    "cdc_pneumonia": ("CDC — Pneumonia",
                      "https://www.cdc.gov/pneumonia/index.html"),
    "who_pneumonia": ("WHO — Pneumonia fact sheet",
                      "https://www.who.int/news-room/fact-sheets/detail/pneumonia"),
    "rp_opacity": ("Radiopaedia — Air space opacification",
                   "https://radiopaedia.org/articles/air-space-opacification"),
    "mlp_cxr": ("MedlinePlus — Chest x-ray",
                "https://medlineplus.gov/ency/article/003804.htm"),
}

INFO = {
    "en": {
        "COVID": {
            "name": "COVID-19",
            "what": "An infectious disease caused by the SARS-CoV-2 virus, spread mainly between people who are in "
                    "close contact. Most people have a mild illness, but it can cause pneumonia — especially in older "
                    "adults and people with long-term health conditions.",
            "xray": "The X-ray is often normal early on. When changes appear, they are usually hazy "
                    "(\"ground-glass\") or denser patches in both lungs, mostly in the outer and lower parts.",
            "symptoms": ["Fever or chills", "Cough", "Shortness of breath or difficulty breathing", "Sore throat",
                         "Congestion or runny nose", "New loss of taste or smell", "Tiredness, muscle or body aches",
                         "Headache", "Nausea, vomiting or diarrhea"],
            "doctor": "Contact a doctor if symptoms get worse, or early on if you are at higher risk (older age, "
                      "pregnancy, chronic illness, weak immune system). **Seek emergency care immediately** for "
                      "trouble breathing, persistent chest pain or pressure, new confusion, being unable to wake or "
                      "stay awake, or pale, gray or blue lips, nails or skin.",
            "sources": ["who_covid", "cdc_covid", "mlp_covid", "rp_covid"],
        },
        "Viral Pneumonia": {
            "name": "Viral Pneumonia",
            "what": "An infection of the lungs caused by a virus, such as influenza (flu) or RSV. The small air sacs "
                    "in the lungs become inflamed and may fill with fluid, which makes breathing harder.",
            "xray": "Usually patchy or streaky shadows in both lungs, often around the airways. The appearance "
                    "varies and can look similar to other types of pneumonia.",
            "symptoms": ["Cough (sometimes with mucus)", "Fever and shaking chills", "Shortness of breath",
                         "Chest pain that gets worse with deep breathing or coughing", "Headache, tiredness, "
                         "loss of appetite", "Sweating", "Confusion (more common in older people)"],
            "doctor": "See a doctor if you have a cough with fever, shortness of breath or chest pain. Babies, "
                      "older adults and people with a weak immune system should be checked early. **Seek emergency "
                      "care** for severe difficulty breathing, bluish lips or nails, or confusion.",
            "sources": ["mlp_viral", "mlp_pneumonia", "cdc_pneumonia", "who_pneumonia"],
        },
        "Lung_Opacity": {
            "name": "Lung Opacity",
            "what": "Not a single disease, but an X-ray finding: part of the lung looks whiter than normal because "
                    "the air in it has been replaced by something else — such as pus (infection), fluid, blood or "
                    "cells — or because part of the lung has collapsed. In this project's dataset these images are "
                    "mostly non-COVID lung infections.",
            "xray": "A hazy or white patch where the lung should look dark. It may affect one area or several, and "
                    "can blur the normal outline of the heart or diaphragm.",
            "symptoms": ["Depend on the cause", "With infection: cough, fever, shortness of breath, chest pain",
                         "Some people have no symptoms at all"],
            "doctor": "Any unexplained lung opacity should be reviewed by a doctor, who may order further tests to "
                      "find the cause. **Seek emergency care** for severe difficulty breathing, coughing up blood, "
                      "or chest pain.",
            "sources": ["rp_opacity", "mlp_pneumonia", "mlp_cxr"],
        },
        "Normal": {
            "name": "Normal",
            "what": "The model did not find signs of COVID-19, viral pneumonia or lung opacity in this image.",
            "xray": "Both lungs look evenly dark (filled with air) with fine lung markings, no white patches, a "
                    "normal-sized heart, and sharp outlines of the diaphragm.",
            "symptoms": ["None expected from the X-ray itself",
                         "A normal X-ray does not rule out every illness — early infections and some other "
                         "problems may not show on an X-ray"],
            "doctor": "If you have symptoms such as cough, fever, shortness of breath or chest pain, see a doctor "
                      "anyway — a normal result from this tool is not a clean bill of health.",
            "sources": ["mlp_cxr", "mlp_pneumonia"],
        },
    },
    "ar": {
        "COVID": {
            "name": "كوفيد-19",
            "what": "مرض مُعدٍ يسببه فيروس سارس-كوف-2، وينتقل غالبًا بين الأشخاص المخالطين عن قرب. تكون الإصابة "
                    "خفيفة لدى معظم الناس، لكنه قد يسبب التهابًا رئويًا، خاصة لدى كبار السن وأصحاب الأمراض المزمنة.",
            "xray": "تكون صورة الأشعة طبيعية غالبًا في البداية. وعند ظهور تغيّرات تكون عادةً بقعًا ضبابية "
                    "(«الزجاج المصنفر») أو أكثر كثافة في الرئتين كلتيهما، وبشكل أكبر في الأجزاء الخارجية والسفلية.",
            "symptoms": ["حمّى أو قشعريرة", "سعال", "ضيق في التنفس أو صعوبة في التنفس", "التهاب الحلق",
                         "انسداد الأنف أو سيلانه", "فقدان حاسة التذوق أو الشم حديثًا", "تعب وآلام في العضلات أو الجسم",
                         "صداع", "غثيان أو قيء أو إسهال"],
            "doctor": "تواصل مع الطبيب إذا ازدادت الأعراض سوءًا، أو مبكرًا إذا كنت من الفئات الأكثر عرضة للخطر "
                      "(كبار السن، الحوامل، أصحاب الأمراض المزمنة أو ضعف المناعة). **اطلب الرعاية الطارئة فورًا** عند "
                      "صعوبة التنفس، أو ألم أو ضغط مستمر في الصدر، أو تشوّش ذهني جديد، أو عدم القدرة على الاستيقاظ "
                      "أو البقاء مستيقظًا، أو شحوب أو ازرقاق الشفاه أو الأظافر أو الجلد.",
            "sources": ["who_covid", "cdc_covid", "mlp_covid", "rp_covid"],
        },
        "Viral Pneumonia": {
            "name": "التهاب رئوي فيروسي",
            "what": "عدوى في الرئتين يسببها فيروس، مثل فيروس الإنفلونزا أو الفيروس المخلوي التنفسي. تلتهب الحويصلات "
                    "الهوائية الصغيرة في الرئتين وقد تمتلئ بالسوائل، مما يجعل التنفس أصعب.",
            "xray": "تظهر عادةً ظلال متفرقة أو خطّية في الرئتين كلتيهما، غالبًا حول الممرات الهوائية. يختلف الشكل من "
                    "حالة لأخرى وقد يشبه أنواعًا أخرى من الالتهاب الرئوي.",
            "symptoms": ["سعال (أحيانًا مع بلغم)", "حمّى وقشعريرة", "ضيق في التنفس",
                         "ألم في الصدر يزداد مع التنفس العميق أو السعال", "صداع وتعب وفقدان الشهية", "تعرّق",
                         "تشوّش ذهني (أكثر شيوعًا لدى كبار السن)"],
            "doctor": "راجع الطبيب إذا كان لديك سعال مع حمّى أو ضيق في التنفس أو ألم في الصدر. ينبغي فحص الرضّع "
                      "وكبار السن وضعاف المناعة مبكرًا. **اطلب الرعاية الطارئة** عند صعوبة التنفس الشديدة، أو ازرقاق "
                      "الشفاه أو الأظافر، أو التشوّش الذهني.",
            "sources": ["mlp_viral", "mlp_pneumonia", "cdc_pneumonia", "who_pneumonia"],
        },
        "Lung_Opacity": {
            "name": "عتامة رئوية",
            "what": "ليست مرضًا واحدًا، بل هي علامة تظهر في صورة الأشعة: جزء من الرئة يبدو أكثر بياضًا من الطبيعي لأن "
                    "الهواء فيه حلّ محلّه شيء آخر — مثل القيح (عدوى) أو السوائل أو الدم أو الخلايا — أو لأن جزءًا من "
                    "الرئة قد انخمص. في بيانات هذا المشروع، معظم هذه الصور لحالات عدوى رئوية غير كوفيد.",
            "xray": "بقعة ضبابية أو بيضاء في مكان يُفترض أن يبدو داكنًا. قد تشمل منطقة واحدة أو عدة مناطق، وقد تُخفي "
                    "الحدود الطبيعية للقلب أو الحجاب الحاجز.",
            "symptoms": ["تعتمد على السبب", "في حال العدوى: سعال، حمّى، ضيق في التنفس، ألم في الصدر",
                         "قد لا تظهر أي أعراض لدى بعض الأشخاص"],
            "doctor": "ينبغي أن يراجع الطبيب أي عتامة رئوية غير مفسَّرة، وقد يطلب فحوصات إضافية لمعرفة السبب. "
                      "**اطلب الرعاية الطارئة** عند صعوبة التنفس الشديدة، أو السعال المصحوب بالدم، أو ألم الصدر.",
            "sources": ["rp_opacity", "mlp_pneumonia", "mlp_cxr"],
        },
        "Normal": {
            "name": "طبيعي",
            "what": "لم يجد النموذج علامات على كوفيد-19 أو الالتهاب الرئوي الفيروسي أو العتامة الرئوية في هذه الصورة.",
            "xray": "تبدو الرئتان داكنتين بشكل متساوٍ (ممتلئتين بالهواء) مع علامات رئوية دقيقة، دون بقع بيضاء، "
                    "وبحجم قلب طبيعي وحدود واضحة للحجاب الحاجز.",
            "symptoms": ["لا يُتوقع وجود أعراض بناءً على صورة الأشعة نفسها",
                         "الأشعة الطبيعية لا تنفي وجود أي مرض — فقد لا تظهر العدوى المبكرة وبعض المشكلات الأخرى في "
                         "صورة الأشعة"],
            "doctor": "إذا كانت لديك أعراض مثل السعال أو الحمّى أو ضيق التنفس أو ألم الصدر، فراجع الطبيب على أي حال — "
                      "النتيجة الطبيعية من هذه الأداة لا تعني أنك سليم تمامًا.",
            "sources": ["mlp_cxr", "mlp_pneumonia"],
        },
    },
}

# Order used when listing all classes
CLASS_ORDER = ["COVID", "Viral Pneumonia", "Lung_Opacity", "Normal"]
