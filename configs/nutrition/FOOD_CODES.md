# Food codes (camera-ready)

Energy and macronutrient labels are computed from the measured mass of each ingredient and the
nutrient values of its **cooked** food code in the Standard Tables of Food Composition in Japan 2020
(Eighth Revised Edition). This page lists every code used by the camera-ready labels
(`camera_ready/`); it matches supplementary Table 2 of the camera-ready paper.

- **Food name** is the name of the code in the composition table (Japanese).
- **Note** records where the table has no entry for the exact preparation or species, and the nearest entry used.
- The same data as CSV: `food_codes.csv`. Machine-readable map: `camera_ready/recipe_foodcode_map.json`.

87 dish–ingredient entries, 58 ingredients, 65 distinct food codes.

## Pork and Potato Stew — 豚肉・ジャガイモ・ニンジン・玉ねぎ (`recipe_01`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `pork` | 豚もも薄切り肉 | 11133 | ＜畜肉類＞ぶた [大型種肉] もも 皮下脂肪なし ゆで | fat-on round; table has no fat-on boiled entry, lean entry used |
| `potato` | じゃがいも | 02019 | ＜いも類＞じゃがいも 塊茎 水煮 |  |
| `carrot` | にんじん | 06215 | （にんじん類） にんじん 根 皮むき ゆで |  |
| `onion` | 玉ねぎ | 06155 | （たまねぎ類） たまねぎ りん茎 ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `mirin` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん; `granulated_dashi` 17028 ＜調味料類＞（だし類）顆粒和風だし; `sugar` 03003 （砂糖類） 車糖 上白糖; `vegetable_oil` 14006 （植物油脂類） 調合油.

## Simmered Chicken and Daikon — お酢でやわらか 鶏もも肉と大根のうま煮 (`recipe_02`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `chicken_thigh` | 鶏もも肉 | 11223 | ＜鳥肉類＞にわとり [若鶏肉] もも 皮つき ゆで |  |
| `daikon` | 大根 | 06135 | （だいこん類） だいこん 根 皮むき ゆで |  |
| `carrot` | にんじん | 06215 | （にんじん類） にんじん 根 皮むき ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `sugar` 03003 （砂糖類） 車糖 上白糖; `vinegar` 17016 ＜調味料類＞（食酢類）米酢; `mirin` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `vegetable_oil` 14006 （植物油脂類） 調合油.

## Stir-Fried Pork and Vegetables — 豚肉・キャベツ・にんじん・もやし・ピーマン (`recipe_03`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `pork` | 豚もも薄切り肉 | 11132 | ＜畜肉類＞ぶた [大型種肉] もも 皮下脂肪なし 焼き | fat-on round; table has no fat-on grilled entry, lean entry used |
| `cabbage` | キャベツ | 06333 | （キャベツ類） キャベツ 結球葉 油いため |  |
| `carrot` | にんじん | 06345 | （にんじん類） にんじん 根 皮むき 油いため |  |
| `bean_sprouts` | もやし | 06292 | （もやし類） りょくとうもやし ゆで | stir-fried; boiled entry used (no stir-fried entry) |
| `green_pepper` | ピーマン | 06246 | （ピーマン類） 青ピーマン 果実 油いため |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `cake_flour` 01015 こむぎ [小麦粉] 薄力粉 1等; `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `oyster_sauce` 17031 ＜調味料類＞（調味ソース類）オイスターソース; `chicken_stock_powder` 17093 ＜調味料類＞（だし類）顆粒中華だし; `vegetable_oil` 14006 （植物油脂類） 調合油.

## Miso-Glazed Pork with Onion — 豚肉と玉ねぎのみそ炒め (`recipe_04`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `pork` | 豚もも薄切り肉 | 11132 | ＜畜肉類＞ぶた [大型種肉] もも 皮下脂肪なし 焼き | fat-on round; table has no fat-on grilled entry, lean entry used |
| `onion` | 玉ねぎ | 06336 | （たまねぎ類） たまねぎ りん茎 油いため |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `mixed_miso` 17045 ＜調味料類＞（みそ類）米みそ 淡色辛みそ; `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `sugar` 03003 （砂糖類） 車糖 上白糖; `vegetable_oil` 14006 （植物油脂類） 調合油.

## Cabbage and Ham Coleslaw — コールスロー (`recipe_05`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `cabbage` | キャベツ | 06061 | （キャベツ類） キャベツ 結球葉 生 |  |
| `carrot` | にんじん | 06214 | （にんじん類） にんじん 根 皮むき 生 |  |
| `ham` | ハム | 11176 | ＜畜肉類＞ぶた [ハム類] ロースハム |  |
| `corn` | コーン | 06180 | （とうもろこし類） スイートコーン 缶詰 ホールカーネルスタイル |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `salt` 17012 ＜調味料類＞（食塩類）食塩; `mayonnaise` 17042 ＜調味料類＞（ドレッシング類）マヨネーズ 全卵型; `sugar` 03003 （砂糖類） 車糖 上白糖; `vinegar` 17016 ＜調味料類＞（食酢類）米酢.

## Mixed Rice with Chicken and Vegetables — 五目炊き込みご飯 (`recipe_06`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `rice` | 米・ご飯 | 01088 | こめ [水稲めし] 精白米 うるち米 |  |
| `chicken_thigh` | 鶏もも肉 | 11223 | ＜鳥肉類＞にわとり [若鶏肉] もも 皮つき ゆで |  |
| `carrot` | にんじん | 06215 | （にんじん類） にんじん 根 皮むき ゆで |  |
| `shimeji` | しめじ | 08017 | （しめじ類） ぶなしめじ ゆで |  |
| `konjac` | こんにゃく | 02003 | ＜いも類＞こんにゃく 板こんにゃく 精粉こんにゃく |  |
| `fried_tofu` | 油揚げ | 04086 | だいず [豆腐・油揚げ類] 油揚げ 油抜き ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `soy_sauce_chicken` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `mirin` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん; `salt` 17012 ＜調味料類＞（食塩類）食塩; `soy_sauce_rice` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `granulated_dashi` 17028 ＜調味料類＞（だし類）顆粒和風だし.

## Stir-Fried Bok Choy with Egg — まいたけ・チンゲン菜のふんわり玉子炒め (`recipe_07`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `maitake` | まいたけ | 08051 | まいたけ 油いため |  |
| `qing_geng_cai` | チンゲン菜 | 06338 | チンゲンサイ 葉 油いため |  |
| `egg` | 卵 | 12005 | 鶏卵 全卵 ゆで | scrambled; boiled entry used (no fried entry) |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `mayonnaise` 17042 ＜調味料類＞（ドレッシング類）マヨネーズ 全卵型; `sesame_oil` 14002 （植物油脂類） ごま油; `chicken_stock_powder` 17093 ＜調味料類＞（だし類）顆粒中華だし.

## Simmered Chicken and Root Vegetables — 筑前煮 (`recipe_08`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `chicken_thigh` | 鶏もも肉 | 11223 | ＜鳥肉類＞にわとり [若鶏肉] もも 皮つき ゆで |  |
| `carrot` | にんじん | 06215 | （にんじん類） にんじん 根 皮むき ゆで |  |
| `konjac` | こんにゃく | 02003 | ＜いも類＞こんにゃく 板こんにゃく 精粉こんにゃく |  |
| `lotus_root` | れんこん | 06318 | れんこん 根茎 ゆで |  |
| `burdock` | ごぼう | 06085 | ごぼう 根 ゆで |  |
| `bamboo_shoot` | たけのこ | 06151 | たけのこ 水煮缶詰 |  |
| `taro` | 里芋 | 02011 | ＜いも類＞（さといも類） さといも 球茎 水煮 |  |
| `snow_peas` | 絹さや | 06021 | （えんどう類） さやえんどう 若ざや ゆで |  |
| `shiitake` | しいたけ | 08040 | しいたけ 生しいたけ 菌床栽培 ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `vegetable_oil` 14006 （植物油脂類） 調合油; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `mirin_simmer` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん; `mirin_finish` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん.

## Spicy Glass Noodles with Pork — 麻婆春雨 (`recipe_09`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `ground_pork` | 豚ひき肉 | 11280 | ＜畜肉類＞ぶた [ひき肉] 焼き |  |
| `mung_bean_vermicelli` | 春雨 | 02061 | ＜でん粉・でん粉製品＞（でん粉製品） はるさめ 緑豆はるさめ ゆで |  |
| `garlic_chives` | にら | 06344 | （にら類） にら 葉 油いため |  |
| `long_negi` | 長ねぎ | 06351 | （ねぎ類） 根深ねぎ 葉 軟白 油いため |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `garlic_paste` 17076 ＜香辛料類＞にんにく おろし; `ginger_paste` 17069 ＜香辛料類＞しょうが おろし; `vegetable_oil` 14006 （植物油脂類） 調合油; `doubanjiang` 17004 ＜調味料類＞（辛味調味料類） トウバンジャン; `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `sugar` 03003 （砂糖類） 車糖 上白糖; `salt` 17012 ＜調味料類＞（食塩類）食塩; `sesame_oil` 14002 （植物油脂類） ごま油; `potato_starch` 02034 ＜でん粉・でん粉製品＞（でん粉類） じゃがいもでん粉.

## Steamed Rice — 白米・ご飯 (`recipe_10`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `rice` | 白米・ご飯 | 01088 | こめ [水稲めし] 精白米 うるち米 |  |

## Salt-Grilled Salmon — 焼き鮭 (`recipe_11`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `salmon_flesh` | 鮭の身 | 10136 | ＜魚類＞（さけ・ます類） しろさけ 焼き |  |
| `salmon_skin` | 鮭の皮 | 10136 | ＜魚類＞（さけ・ます類） しろさけ 焼き | skin; same code as the flesh (no skin entry); zero mass in the labels |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `vegetable_oil` 14006 （植物油脂類） 調合油.

## Sweet-and-Sour Chicken with Pumpkin — ささみとかぼちゃの甘酢炒め (`recipe_12`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `chicken_tenderloin` | ささみ | 11228 | ＜鳥肉類＞にわとり [若鶏肉] ささ身 焼き |  |
| `pumpkin` | かぼちゃ | 06332 | （かぼちゃ類） 西洋かぼちゃ 果実 焼き |  |
| `shimeji` | しめじ | 08046 | （しめじ類） ぶなしめじ 油いため |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `potato_starch` 02034 ＜でん粉・でん粉製品＞（でん粉類） じゃがいもでん粉; `vegetable_oil` 14006 （植物油脂類） 調合油; `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `sugar` 03003 （砂糖類） 車糖 上白糖; `vinegar` 17016 ＜調味料類＞（食酢類）米酢; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `ketchup` 17036 ＜調味料類＞（トマト加工品類）トマトケチャップ.

## Stir-Fried Eggplant with Tuna — ナスとツナの和え物 (`recipe_13`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `eggplant` | なす | 06192 | （なす類） なす 果実 ゆで |  |
| `canned_tuna` | ツナ油漬け・油切り後 | 10263 | ＜魚類＞（まぐろ類） 缶詰 油漬 フレーク ライト |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `sesame_oil` 14002 （植物油脂類） ごま油; `chicken_stock_powder` 17093 ＜調味料類＞（だし類）顆粒中華だし; `ponzu_soy` 17110 ＜調味料類＞（調味ソース類）ぽん酢しょうゆ.

## Simmered Beef and Tofu — すき煮 (`recipe_14`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `beef` | 牛肉 | 11269 | ＜畜肉類＞うし [輸入牛肉] リブロース 脂身つき ゆで | sliced beef, cut and origin unspecified; imported rib loin, boiled |
| `firm_tofu` | 木綿豆腐 | 04032 | だいず [豆腐・油揚げ類] 木綿豆腐 |  |
| `onion` | 玉ねぎ | 06155 | （たまねぎ類） たまねぎ りん茎 ゆで |  |
| `shirataki` | しらたき | 02005 | ＜いも類＞こんにゃく しらたき |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `sugar` 03003 （砂糖類） 車糖 上白糖; `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `mirin` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん; `granulated_dashi` 17028 ＜調味料類＞（だし類）顆粒和風だし; `vegetable_oil` 14006 （植物油脂類） 調合油.

## Lettuce and Tomato Salad — ミニトマトとレタスのサラダ (`recipe_15`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `mini_tomato` | ミニトマト | 06183 | （トマト類） ミニトマト 果実 生 |  |
| `lettuce` | レタス | 06312 | （レタス類） レタス 土耕栽培 結球葉 生 |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `consomme` 17027 ＜調味料類＞（だし類）固形ブイヨン; `vinegar` 17016 ＜調味料類＞（食酢類）米酢; `olive_oil` 14001 （植物油脂類） オリーブ油.

## Simmered Yellowtail and Daikon — ぶり大根 (`recipe_16`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `daikon` | 大根・皮むき | 06135 | （だいこん類） だいこん 根 皮むき ゆで |  |
| `yellowtail` | ぶり・熱湯処理後 | 10242 | ＜魚類＞ぶり 成魚 焼き | simmered; grilled entry used (no simmered entry) |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `mirin` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん; `sugar` 03003 （砂糖類） 車糖 上白糖; `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `ginger_paste` 17069 ＜香辛料類＞しょうが おろし.

## Stir-Fried Seafood and Cabbage — キャベツとシーフードのオイル蒸し (`recipe_17`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `shrimp` | エビ（解凍後） | 10328 | ＜えび・かに類＞（えび類） しばえび 生 | frozen seafood mix; species approximated (shiba shrimp) |
| `scallop` | 貝・ホタテ（解凍後） | 10312 | ＜貝類＞ほたてがい 水煮 |  |
| `squid` | イカ（解凍後） | 10342 | ＜いか・たこ類＞（いか類） あかいか 生 | frozen seafood mix; species approximated (neon flying squid) |
| `cabbage` | キャベツ（ざく切り） | 06062 | （キャベツ類） キャベツ 結球葉 ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `olive_oil` 14001 （植物油脂類） オリーブ油; `garlic_paste` 17076 ＜香辛料類＞にんにく おろし; `consomme` 17027 ＜調味料類＞（だし類）固形ブイヨン.

## Chicken and Broccoli Sesame Salad — 鶏むね肉と彩野菜のレンジ蒸し (`recipe_18`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `chicken_breast` | 鶏むね肉 | 11288 | ＜鳥肉類＞にわとり [若鶏肉] むね 皮なし 焼き | microwave-steamed; grilled entry used (no steamed entry) |
| `onion` | 玉ねぎ | 06155 | （たまねぎ類） たまねぎ りん茎 ゆで |  |
| `carrot` | にんじん | 06215 | （にんじん類） にんじん 根 皮むき ゆで |  |
| `broccoli` | ブロッコリー | 06264 | ブロッコリー 花序 ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `sesame_oil` 14002 （植物油脂類） ごま油; `mayonnaise` 17042 ＜調味料類＞（ドレッシング類）マヨネーズ 全卵型; `sugar` 03003 （砂糖類） 車糖 上白糖; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `vinegar` 17016 ＜調味料類＞（食酢類）米酢.

## Pumpkin and Sweet Potato Salad — 三種野菜とベーコンの炒め物（炒りごまなし） (`recipe_19`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `sweet_potato` | さつまいも | 02008 | ＜いも類＞（さつまいも類）さつまいも 塊根 皮むき 焼き |  |
| `pumpkin` | かぼちゃ（解凍後） | 06332 | （かぼちゃ類） 西洋かぼちゃ 果実 焼き |  |
| `broccoli` | ブロッコリー（解凍後） | 06264 | ブロッコリー 花序 ゆで | stir-fried; boiled entry used (no stir-fried entry) |
| `bacon` | ベーコン | 11183 | ＜畜肉類＞ぶた [ベーコン類] ベーコン |  |
| `white_sesame` | 白いりごま | 05018 | ごま いり | zero mass in the labels |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `cooking_sake` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `oyster_sauce` 17031 ＜調味料類＞（調味ソース類）オイスターソース; `mirin` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん; `sugar` 03003 （砂糖類） 車糖 上白糖; `sesame_oil` 14002 （植物油脂類） ごま油.

## Pork and Vegetable Curry — カレーソース（ご飯なし） (`recipe_20`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `pork_belly` | 豚バラ肉 | 11277 | ＜畜肉類＞ぶた [大型種肉] ばら 脂身つき 焼き | simmered in curry; grilled entry used (no boiled belly entry) |
| `carrot` | にんじん | 06215 | （にんじん類） にんじん 根 皮むき ゆで |  |
| `onion` | 玉ねぎ | 06155 | （たまねぎ類） たまねぎ りん茎 ゆで |  |
| `potato` | じゃがいも | 02019 | ＜いも類＞じゃがいも 塊茎 水煮 |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `curry_roux` 17051 ＜調味料類＞（ルウ類） カレールウ; `ginger_paste` 17069 ＜香辛料類＞しょうが おろし; `garlic_paste` 17076 ＜香辛料類＞にんにく おろし; `vegetable_oil` 14006 （植物油脂類） 調合油.

## Octopus and Cucumber Vinegar Salad — きゅうりの酢の物 (`recipe_21`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `cucumber` | きゅうり（塩もみ後） | 06065 | きゅうり 果実 生 |  |
| `wakame` | わかめ（戻し後） | 09041 | わかめ 乾燥わかめ 素干し 水戻し |  |
| `octopus` | たこ（茹で・水切り後） | 10362 | ＜いか・たこ類＞（たこ類） まだこ ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `vinegar` 17016 ＜調味料類＞（食酢類）米酢; `sugar` 03003 （砂糖類） 車糖 上白糖.

## Seasoned Spinach — ほうれん草のお浸し (`recipe_22`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `spinach` | ほうれん草（熱湯後） | 06268 | ほうれんそう 葉 通年平均 ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `soy_sauce` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `mirin` 16025 ＜アルコール飲料類＞（混成酒類）みりん 本みりん; `granulated_dashi` 17028 ＜調味料類＞（だし類）顆粒和風だし.

## Mackerel and Tomato Stew — サバ缶で簡単 トマト煮 (`recipe_23`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `mackerel_canned` | サバ（固形分） | 10164 | ＜魚類＞（さば類） 缶詰 水煮 |  |
| `onion` | 玉ねぎ | 06155 | （たまねぎ類） たまねぎ りん茎 ゆで |  |
| `zucchini` | ズッキーニ | 06116 | ズッキーニ 果実 生 | stewed; raw entry used (no boiled entry) |
| `canned_tomato` | ホールトマト缶 | 06184 | （トマト類） 缶詰 ホール 食塩無添加 |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `mackerel_juice_proxy` 10164 ＜魚類＞（さば類） 缶詰 水煮; `garlic_paste` 17076 ＜香辛料類＞にんにく おろし; `solid_bouillon` 17027 ＜調味料類＞（だし類）固形ブイヨン; `olive_oil` 14001 （植物油脂類） オリーブ油.

## Beef and Asparagus Stir-Fry — 玉ねぎと牛肉のオイスターソース炒め (`recipe_24`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `beef` | 牛もも薄切り肉 | 11270 | ＜畜肉類＞うし [輸入牛肉] もも 皮下脂肪なし 焼き | round; origin not recorded (domestic 245 vs imported 253 kcal/100 g) |
| `onion` | 玉ねぎ | 06336 | （たまねぎ類） たまねぎ りん茎 油いため |  |
| `asparagus` | アスパラガス（ゆで後） | 06008 | アスパラガス 若茎 ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `cooking_sake_A` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `soy_sauce_A` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `potato_starch_A` 02034 ＜でん粉・でん粉製品＞（でん粉類） じゃがいもでん粉; `cooking_sake_B` 16001 ＜アルコール飲料類＞（醸造酒類） 清酒 普通酒; `oyster_sauce_B` 17031 ＜調味料類＞（調味ソース類）オイスターソース; `soy_sauce_B` 17007 ＜調味料類＞（しょうゆ類）こいくちしょうゆ; `chicken_stock_B` 17093 ＜調味料類＞（だし類）顆粒中華だし; `potato_starch_C` 02034 ＜でん粉・でん粉製品＞（でん粉類） じゃがいもでん粉.

## Bean Sprout and Greens Namul — 小松菜と人参の丸鶏ナムル (`recipe_25`)

| Ingredient | | Food code | Food name | Note |
|---|---|---|---|---|
| `komatsuna` | 小松菜 | 06087 | こまつな 葉 ゆで |  |
| `carrot` | にんじん | 06215 | （にんじん類） にんじん 根 皮むき ゆで |  |
| `bean_sprouts` | もやし | 06292 | （もやし類） りょくとうもやし ゆで |  |

Seasonings (estimated residual mass, see `camera_ready/seasoning_recipe_ratio_spec.json`): `sesame_oil` 14002 （植物油脂類） ごま油; `chicken_stock_powder` 17093 ＜調味料類＞（だし類）顆粒中華だし.
