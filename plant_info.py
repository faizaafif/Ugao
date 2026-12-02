"""Disease knowledge base for the 21 classes the model is trained on (Apple, Corn, Potato, Tomato).

Keys match the dataset folder names (and therefore the class names stored in the model checkpoint).
"""

HEALTHY_TREATMENT = [
    "No treatment needed. The leaf shows no signs of disease.",
    "Keep watering at the base of the plant rather than over the leaves.",
    "Continue checking leaves weekly so problems are caught early.",
]

HEALTHY_PREVENTION = [
    "Water early in the day so foliage dries quickly.",
    "Space plants for good air circulation.",
    "Remove fallen leaves and plant debris regularly.",
    "Rotate crops each season to break disease cycles.",
]

DISEASES = {
    # ---------------------------------------------------------------- Apple
    "Apple___Apple_scab": {
        "plant": "Apple",
        "name": "Apple Scab",
        "short": "Olive-green to black velvety spots on leaves; scabby, cracked fruit.",
        "description": (
            "A fungal disease that causes olive-green spots with a velvety surface on "
            "leaves, which turn dark brown to black. Infected fruit develops corky, "
            "cracked scabs, and badly affected leaves yellow and drop early."
        ),
        "cause": "Fungus (Venturia inaequalis)",
        "about": (
            "The fungus overwinters in fallen leaves. In spring, rain releases spores "
            "that infect young leaves and fruit; long periods of leaf wetness in cool "
            "weather (about 15-24 °C) give the most infection."
        ),
        "treatment": [
            "Remove and destroy badly infected leaves and fruit.",
            "Apply a protective fungicide (e.g., Captan, Mancozeb or Myclobutanil) "
            "following label directions, starting at bud break in wet seasons.",
            "Repeat sprays after rain during the main infection period in spring.",
        ],
        "prevention": [
            "Rake up and destroy fallen leaves in autumn, or shred them to speed decay.",
            "Prune to open the canopy so leaves dry quickly.",
            "Plant scab-resistant varieties where possible.",
            "Avoid overhead irrigation.",
        ],
    },
    "Apple___Black_rot": {
        "plant": "Apple",
        "name": "Black Rot",
        "short": "Purple-edged 'frog-eye' leaf spots; fruit rots from the blossom end.",
        "description": (
            "A fungal disease that causes small purple spots on leaves that enlarge "
            "into brown 'frog-eye' spots with purple borders. It also causes cankers "
            "on branches and a firm black rot of the fruit."
        ),
        "cause": "Fungus (Botryosphaeria obtusa)",
        "about": (
            "The fungus survives in dead wood, cankers and mummified fruit left on the "
            "tree. Spores spread in warm, wet weather, and stressed or wounded trees "
            "are most at risk."
        ),
        "treatment": [
            "Prune out dead branches and cankers, cutting well below the infected area.",
            "Remove mummified fruit from the tree and the ground.",
            "Apply a fungicide (e.g., Captan) from petal fall through summer in wet seasons.",
        ],
        "prevention": [
            "Keep trees vigorous with proper watering and feeding.",
            "Remove dead wood and prunings from the orchard.",
            "Avoid wounding bark and fruit.",
            "Clean up fallen fruit and leaves after harvest.",
        ],
    },
    "Apple___Cedar_apple_rust": {
        "plant": "Apple",
        "name": "Cedar Apple Rust",
        "short": "Bright yellow-orange spots on the upper leaf surface.",
        "description": (
            "A rust disease that causes bright yellow to orange spots on apple leaves, "
            "often with tiny black dots in the centre. Small tube-like structures may "
            "form on the underside of the leaf later in the season."
        ),
        "cause": "Fungus (Gymnosporangium juniperi-virginianae)",
        "about": (
            "The fungus needs two hosts: it spends part of its life on juniper (cedar) "
            "trees and part on apple. In wet spring weather, orange galls on junipers "
            "release spores that blow onto nearby apple leaves."
        ),
        "treatment": [
            "Apply a fungicide (e.g., Myclobutanil or Mancozeb) from pink bud until "
            "about a month after petal fall, following label directions.",
            "Remove heavily infected leaves where practical.",
        ],
        "prevention": [
            "Plant rust-resistant apple varieties.",
            "Where possible, remove nearby juniper or cedar trees, or cut off their galls in late winter.",
            "Keep trees well spaced so leaves dry quickly.",
        ],
    },
    "Apple___healthy": {
        "plant": "Apple",
        "name": "Healthy",
        "short": "No disease detected on the apple leaf.",
        "description": "The apple leaf looks healthy with no visible signs of disease.",
        "cause": "None",
        "about": (
            "A healthy apple leaf is evenly green without spots, rust or scabs. Keep "
            "monitoring in wet spring weather, when scab and rust infections start."
        ),
        "treatment": HEALTHY_TREATMENT,
        "prevention": HEALTHY_PREVENTION,
    },
    # ----------------------------------------------------------------- Corn
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "plant": "Corn",
        "name": "Gray Leaf Spot",
        "short": "Long, narrow, rectangular grey-tan lesions between the leaf veins.",
        "description": (
            "A fungal disease that causes long, narrow, rectangular lesions that are "
            "tan to grey and run parallel to the leaf veins. Lesions can merge and "
            "kill large areas of the leaf, reducing yield."
        ),
        "cause": "Fungus (Cercospora zeae-maydis)",
        "about": (
            "The fungus survives on corn residue left on the soil surface. It is "
            "favoured by warm, humid weather with long periods of high humidity or "
            "fog, especially in fields where corn follows corn."
        ),
        "treatment": [
            "Apply a foliar fungicide (e.g., a strobilurin or triazole product) when "
            "lesions appear on the leaves below the ear around tasselling.",
            "Follow local thresholds and label directions for timing.",
        ],
        "prevention": [
            "Rotate corn with other crops for at least one year.",
            "Bury or break down crop residue after harvest.",
            "Grow resistant hybrids in fields with a history of the disease.",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "plant": "Corn",
        "name": "Common Rust",
        "short": "Small, raised, cinnamon-brown pustules on both leaf surfaces.",
        "description": (
            "A fungal disease that produces small, oval, raised pustules on both sides "
            "of the leaf. The pustules are cinnamon-brown and release powdery spores; "
            "they turn dark as the plant matures."
        ),
        "cause": "Fungus (Puccinia sorghi)",
        "about": (
            "Rust spores travel long distances on the wind. Infection is favoured by "
            "cool to moderate temperatures (about 16-23 °C) with heavy dew or high "
            "humidity. Most hybrids tolerate light infections."
        ),
        "treatment": [
            "On susceptible varieties with early, heavy infection, apply a foliar "
            "fungicide following label directions.",
            "Light infections late in the season usually need no treatment.",
        ],
        "prevention": [
            "Plant rust-resistant hybrids.",
            "Plant early so the crop matures before rust builds up.",
            "Monitor fields regularly during cool, humid weather.",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "plant": "Corn",
        "name": "Northern Leaf Blight",
        "short": "Long, cigar-shaped grey-green to tan lesions on the leaves.",
        "description": (
            "A fungal disease that causes large, cigar-shaped lesions 2.5-15 cm long "
            "that are grey-green at first and turn tan. Severe infection before "
            "silking can cause major yield loss."
        ),
        "cause": "Fungus (Exserohilum turcicum)",
        "about": (
            "The fungus survives in infected corn residue. Moderate temperatures "
            "(about 18-27 °C) with heavy dew, frequent rain and high humidity favour "
            "the disease. Lower leaves are usually infected first."
        ),
        "treatment": [
            "Apply a foliar fungicide when lesions appear on the third leaf below the "
            "ear or higher before tasselling, following label directions.",
            "Scout regularly in wet weather to time sprays well.",
        ],
        "prevention": [
            "Grow resistant hybrids.",
            "Rotate with non-host crops such as soybean or wheat.",
            "Till or otherwise break down infected residue after harvest.",
        ],
    },
    "Corn_(maize)___healthy": {
        "plant": "Corn",
        "name": "Healthy",
        "short": "No disease detected on the corn leaf.",
        "description": "The corn leaf looks healthy with no visible signs of disease.",
        "cause": "None",
        "about": (
            "A healthy corn leaf is evenly green without lesions or pustules. Keep "
            "checking the lower leaves in humid weather, when leaf blights and rust spread."
        ),
        "treatment": HEALTHY_TREATMENT,
        "prevention": HEALTHY_PREVENTION,
    },
    # --------------------------------------------------------------- Potato
    "Potato___Early_blight": {
        "plant": "Potato",
        "name": "Early Blight",
        "short": "Brown spots with concentric rings, usually on older leaves.",
        "description": (
            "A common fungal disease that causes dark brown spots with concentric "
            "rings (a 'target' pattern), often surrounded by a yellow halo. Older, "
            "lower leaves are affected first."
        ),
        "cause": "Fungus (Alternaria solani)",
        "about": (
            "The fungus survives in soil and plant debris and spreads by wind and "
            "splashing water. It is most damaging on stressed or nutrient-deficient "
            "plants and in warm weather with heavy dew."
        ),
        "treatment": [
            "Remove and destroy infected lower leaves.",
            "Use a recommended fungicide (e.g., Mancozeb, Chlorothalonil or Azoxystrobin).",
            "Keep plants well fed; nitrogen-starved plants are more susceptible.",
        ],
        "prevention": [
            "Rotate crops: avoid potatoes, tomatoes or peppers in the same bed for 2-3 years.",
            "Use certified disease-free seed potatoes.",
            "Water at the base of plants and avoid wetting the leaves.",
            "Remove plant debris after harvest.",
        ],
    },
    "Potato___Late_blight": {
        "plant": "Potato",
        "name": "Late Blight",
        "short": "Dark, water-soaked spots that spread quickly in wet weather.",
        "description": (
            "A fast-spreading disease that causes large, dark, water-soaked patches "
            "on leaves, often with white fuzzy growth underneath in humid weather. "
            "It can destroy a crop within days and also rots tubers."
        ),
        "cause": "Water mould (Phytophthora infestans)",
        "about": (
            "Late blight caused the Irish potato famine. It thrives in cool, wet "
            "weather and spreads by airborne spores over long distances. It "
            "survives between seasons in infected tubers and cull piles."
        ),
        "treatment": [
            "Act immediately: remove and destroy infected plants (do not compost them).",
            "Apply a protective fungicide (e.g., Chlorothalonil or Mancozeb) to healthy plants nearby.",
            "In severe outbreaks, use a systemic product registered for late blight.",
            "Harvest tubers only after the foliage has died down and is removed, to protect them.",
        ],
        "prevention": [
            "Plant certified disease-free seed potatoes.",
            "Destroy volunteer potatoes and cull piles.",
            "Hill soil over tubers to protect them from spores.",
            "Choose resistant varieties and watch local blight warnings.",
        ],
    },
    "Potato___healthy": {
        "plant": "Potato",
        "name": "Healthy",
        "short": "No disease detected on the potato leaf.",
        "description": "The potato leaf looks healthy with no visible signs of disease.",
        "cause": "None",
        "about": (
            "A healthy potato leaf is uniformly green with no spots or lesions. "
            "Blight risk rises in warm, humid weather, so keep checking regularly."
        ),
        "treatment": HEALTHY_TREATMENT,
        "prevention": HEALTHY_PREVENTION,
    },
    # --------------------------------------------------------------- Tomato
    "Tomato___Bacterial_spot": {
        "plant": "Tomato",
        "name": "Bacterial Spot",
        "short": "Small, dark, water-soaked spots on leaves and scabby spots on fruit.",
        "description": (
            "A bacterial disease that causes small, dark, greasy-looking spots on "
            "leaves, sometimes with a yellow halo. Fruit can develop raised, scabby "
            "spots."
        ),
        "cause": "Bacteria (Xanthomonas spp.)",
        "about": (
            "The bacteria spread through infected seed and transplants, splashing "
            "water and handling of wet plants. Warm, rainy weather favours rapid "
            "spread. Bacterial diseases are hard to control once established."
        ),
        "treatment": [
            "Remove and destroy badly infected leaves and plants.",
            "Spray a copper-based bactericide (often combined with Mancozeb) to slow spread.",
            "Avoid working with plants while they are wet.",
        ],
        "prevention": [
            "Use disease-free seed and healthy transplants.",
            "Water at the base and avoid overhead irrigation.",
            "Rotate crops away from tomatoes and peppers for at least a year.",
            "Disinfect stakes, cages and tools between seasons.",
        ],
    },
    "Tomato___Early_blight": {
        "plant": "Tomato",
        "name": "Early Blight",
        "short": "Brown spots with concentric rings, usually on older leaves.",
        "description": (
            "A common fungal disease that affects leaves, causing dark brown spots "
            "with concentric rings."
        ),
        "cause": "Fungus (Alternaria solani / Alternaria linariae)",
        "about": (
            "Early blight starts on the lowest, oldest leaves and moves upward. "
            "Infected leaves yellow and drop, exposing fruit to sunscald. The fungus "
            "survives in soil and debris and spreads by rain splash."
        ),
        "treatment": [
            "Remove and destroy infected leaves.",
            "Use a recommended fungicide (e.g., Mancozeb, Chlorothalonil).",
            "Maintain proper plant spacing and air circulation.",
        ],
        "prevention": [
            "Mulch around plants to stop soil splashing onto leaves.",
            "Prune the lowest leaves so they do not touch the soil.",
            "Rotate crops away from tomatoes and potatoes for 2-3 years.",
            "Water at the base of plants, early in the day.",
        ],
    },
    "Tomato___Late_blight": {
        "plant": "Tomato",
        "name": "Late Blight",
        "short": "Dark, water-soaked spots that spread quickly in wet weather.",
        "description": (
            "A fast-spreading disease that causes large, dark, water-soaked patches "
            "on leaves and stems, with white fuzzy growth underneath in humid "
            "weather. Fruit develops firm, greasy brown patches."
        ),
        "cause": "Water mould (Phytophthora infestans)",
        "about": (
            "The same pathogen that causes potato late blight. Cool, wet weather "
            "lets it spread rapidly by wind-borne spores, and it can kill plants "
            "within a week or two."
        ),
        "treatment": [
            "Remove and destroy infected plants immediately (do not compost).",
            "Protect nearby plants with a fungicide such as Chlorothalonil or Mancozeb.",
            "Use a systemic product registered for late blight in severe outbreaks.",
        ],
        "prevention": [
            "Do not plant tomatoes next to potatoes.",
            "Choose resistant varieties where available.",
            "Keep foliage dry and space plants for air flow.",
            "Watch local blight forecasts and spray preventively when risk is high.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "plant": "Tomato",
        "name": "Leaf Mold",
        "short": "Pale yellow spots on top, olive-green mould underneath.",
        "description": (
            "A fungal disease that causes pale green to yellow spots on the upper "
            "leaf surface, with olive-green to grey velvety mould on the underside."
        ),
        "cause": "Fungus (Passalora fulva, formerly Cladosporium fulvum)",
        "about": (
            "Leaf mould is mainly a problem in greenhouses and high tunnels, where "
            "humidity stays above 85%. Leaves eventually wither and drop, but fruit "
            "is rarely affected directly."
        ),
        "treatment": [
            "Remove and destroy affected leaves.",
            "Increase ventilation and lower humidity (below 85%).",
            "Apply a fungicide such as Chlorothalonil or a copper product if needed.",
        ],
        "prevention": [
            "Grow resistant varieties.",
            "Space and prune plants to keep air moving.",
            "Water early in the day and avoid wetting leaves.",
            "Clean the greenhouse thoroughly between crops.",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "plant": "Tomato",
        "name": "Septoria Leaf Spot",
        "short": "Many small round spots with grey centres and dark edges.",
        "description": (
            "A fungal disease that causes many small, round spots with dark brown "
            "edges and grey or tan centres, often with tiny black dots inside. Lower "
            "leaves are affected first."
        ),
        "cause": "Fungus (Septoria lycopersici)",
        "about": (
            "Septoria spreads by splashing water and survives on plant debris and "
            "weeds in the nightshade family. Heavy infections strip plants of "
            "leaves, weakening them and exposing fruit to sunscald."
        ),
        "treatment": [
            "Remove infected lower leaves as soon as spots appear.",
            "Apply a fungicide such as Chlorothalonil, Mancozeb or copper.",
            "Avoid overhead watering.",
        ],
        "prevention": [
            "Rotate crops and remove plant debris after harvest.",
            "Mulch to stop soil splash onto leaves.",
            "Stake or cage plants to keep leaves off the ground.",
            "Control nightshade weeds around the garden.",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "plant": "Tomato",
        "name": "Spider Mites",
        "short": "Fine yellow speckling and webbing; leaves turn bronze and dry.",
        "description": (
            "Damage from two-spotted spider mites, tiny pests that feed on the "
            "underside of leaves. Leaves show fine yellow speckling (stippling), "
            "then bronze and dry out; fine webbing may be visible."
        ),
        "cause": "Pest (Tetranychus urticae), not a disease",
        "about": (
            "Spider mites thrive in hot, dry conditions and multiply very quickly. "
            "They are barely visible to the naked eye; check the underside of leaves "
            "with a magnifying glass for moving dots and webbing."
        ),
        "treatment": [
            "Spray the underside of leaves with a strong jet of water to knock mites off.",
            "Apply insecticidal soap, horticultural oil or neem oil, covering leaf undersides.",
            "For heavy infestations, use a registered miticide (e.g., Abamectin, Bifenazate).",
            "Release predatory mites (Phytoseiulus persimilis) in greenhouses.",
        ],
        "prevention": [
            "Keep plants well watered; drought-stressed plants are more attractive to mites.",
            "Avoid broad-spectrum insecticides that kill natural predators.",
            "Check leaf undersides regularly in hot, dry weather.",
            "Remove weeds that host mites.",
        ],
    },
    "Tomato___Target_Spot": {
        "plant": "Tomato",
        "name": "Target Spot",
        "short": "Brown spots with light centres and rings, like a target.",
        "description": (
            "A fungal disease that causes brown leaf spots with light centres and "
            "concentric rings. Spots can merge, causing leaves to yellow and drop, "
            "and fruit may develop sunken lesions."
        ),
        "cause": "Fungus (Corynespora cassiicola)",
        "about": (
            "Target spot is favoured by warm, humid conditions and long periods of "
            "leaf wetness. It is easily confused with early blight; both have "
            "ringed spots."
        ),
        "treatment": [
            "Remove and destroy infected leaves.",
            "Apply a fungicide such as Chlorothalonil, Mancozeb or Azoxystrobin.",
            "Prune the lower canopy to improve air flow.",
        ],
        "prevention": [
            "Space plants and prune to reduce humidity in the canopy.",
            "Rotate crops and remove debris after harvest.",
            "Water at the base and avoid wetting leaves.",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "plant": "Tomato",
        "name": "Yellow Leaf Curl Virus",
        "short": "Leaves curl upward with yellow edges; plants become stunted.",
        "description": (
            "A viral disease spread by whiteflies. Leaves curl upward and become "
            "small, with yellow edges; plants are stunted and drop flowers, so "
            "yields fall sharply."
        ),
        "cause": "Virus (TYLCV, a begomovirus), spread by whiteflies (Bemisia tabaci)",
        "about": (
            "The virus cannot be cured; control depends on managing whiteflies and "
            "removing infected plants. Plants infected young may produce no fruit "
            "at all."
        ),
        "treatment": [
            "There is no cure. Pull up infected plants, bag them and remove them from the garden.",
            "Control whiteflies with yellow sticky traps, insecticidal soap or neem oil.",
            "Use a registered systemic insecticide if whitefly numbers are high.",
        ],
        "prevention": [
            "Plant TYLCV-resistant varieties.",
            "Grow seedlings under insect-proof netting.",
            "Use reflective mulch to repel whiteflies.",
            "Control weeds that host whiteflies.",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "plant": "Tomato",
        "name": "Mosaic Virus",
        "short": "Light and dark green mottling with distorted, fern-like leaves.",
        "description": (
            "A viral disease that causes light and dark green mottling (a mosaic "
            "pattern) on leaves, with curling, distortion and stunted growth."
        ),
        "cause": "Virus (Tomato mosaic virus, ToMV)",
        "about": (
            "The virus is very stable and spreads on hands, tools, clothing and "
            "seed. It can survive for months in plant debris and on surfaces. "
            "There is no cure once a plant is infected."
        ),
        "treatment": [
            "There is no cure. Remove and destroy infected plants.",
            "Disinfect tools, stakes and hands after handling infected plants.",
            "Do not save seed from infected plants.",
        ],
        "prevention": [
            "Plant resistant varieties and certified disease-free seed.",
            "Wash hands before handling plants, especially after using tobacco.",
            "Sanitise tools regularly (e.g., with a 10% bleach solution).",
            "Avoid handling plants when they are wet.",
        ],
    },
    "Tomato___healthy": {
        "plant": "Tomato",
        "name": "Healthy",
        "short": "No disease detected on the tomato leaf.",
        "description": "The tomato leaf looks healthy with no visible signs of disease.",
        "cause": "None",
        "about": (
            "A healthy tomato leaf is evenly green without spots, mottling or "
            "curling. Keep monitoring the lower leaves, where most fungal diseases "
            "start."
        ),
        "treatment": HEALTHY_TREATMENT,
        "prevention": HEALTHY_PREVENTION,
    },
}


# --------------------------------------------------------------------------- weather
# Weather that favours each disease, used by the risk score (services/risk.py).
#   temp:        favourable air temperature range in deg C (approximate values from plant-pathology
#                extension literature; the weather factor is highest inside this range)
#   favoured_by: "wet"  - humidity and rain raise the risk (fungi, bacteria, water moulds)
#                "dry"  - dry weather raises the risk (spider mites)
#                "none" - weather has little direct effect (virus spread by contact)
# Healthy classes have no entry; the risk engine then uses the widest range of that crop's diseases.
DISEASE_WEATHER = {
    "Apple___Apple_scab": {"temp": (13, 24), "favoured_by": "wet"},
    "Apple___Black_rot": {"temp": (20, 30), "favoured_by": "wet"},
    "Apple___Cedar_apple_rust": {"temp": (13, 24), "favoured_by": "wet"},
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {"temp": (22, 30), "favoured_by": "wet"},
    "Corn_(maize)___Common_rust_": {"temp": (16, 23), "favoured_by": "wet"},
    "Corn_(maize)___Northern_Leaf_Blight": {"temp": (18, 27), "favoured_by": "wet"},
    "Potato___Early_blight": {"temp": (20, 30), "favoured_by": "wet"},
    "Potato___Late_blight": {"temp": (10, 25), "favoured_by": "wet"},
    "Tomato___Bacterial_spot": {"temp": (24, 30), "favoured_by": "wet"},
    "Tomato___Early_blight": {"temp": (20, 30), "favoured_by": "wet"},
    "Tomato___Late_blight": {"temp": (10, 25), "favoured_by": "wet"},
    "Tomato___Leaf_Mold": {"temp": (20, 25), "favoured_by": "wet"},
    "Tomato___Septoria_leaf_spot": {"temp": (20, 25), "favoured_by": "wet"},
    "Tomato___Spider_mites Two-spotted_spider_mite": {"temp": (27, 35), "favoured_by": "dry"},
    "Tomato___Target_Spot": {"temp": (20, 30), "favoured_by": "wet"},
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {"temp": (25, 32), "favoured_by": "dry"},
    "Tomato___Tomato_mosaic_virus": {"temp": (18, 30), "favoured_by": "none"},
}


def is_healthy(class_name: str) -> bool:
    return class_name.endswith("healthy")
