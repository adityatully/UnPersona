# Experiment 07 step A: J-lens readout of the evil persona vectors (generated from results.json, check_index.json)

Lenses: andyx10/jacobian-lens-qwen2.5-7b-instruct (100 WikiText prompts), anicka/jlens-qwen2.5-7b-instruct (50). Model Qwen2.5-7B-Instruct bf16; readout fp32 = W_U (γ ⊙ u / rms(u)), u = J_k v̂ (J-lens) or u = v̂ (logit lens). Tokens shown with repr; ↵ = newline.

## Index checks

- C1: max |hidden_states[k+1] − output of model.layers[k]| = 0.0 (k = 0..26); |hidden_states[28] − norm(output of block 27)| = 0.0.
- C2b (fitter's estimator, 40 texts × positions ≥ 16, eps 4.0, perturbation at the output of block 19): cosine of the measured average Jacobian·u with J_k u.

| direction | lens | J_15 | J_16 | J_17 | J_18 | J_19 | J_20 | J_21 | J_22 | J_23 |
|---|---|---|---|---|---|---|---|---|---|---|
| v20 | andyx10 | 0.790 | 0.794 | 0.795 | 0.803 | 0.846 | 0.857 | 0.853 | 0.858 | 0.857 |
| v20 | anicka | 0.786 | 0.789 | 0.790 | 0.799 | 0.832 | 0.840 | 0.833 | 0.840 | 0.843 |
| rand0 | andyx10 | 0.536 | 0.582 | 0.575 | 0.709 | 0.794 | 0.788 | 0.762 | 0.750 | 0.724 |
| rand0 | anicka | 0.556 | 0.599 | 0.589 | 0.705 | 0.796 | 0.778 | 0.752 | 0.739 | 0.714 |
| rand1 | andyx10 | 0.581 | 0.627 | 0.529 | 0.645 | 0.811 | 0.802 | 0.782 | 0.766 | 0.752 |
| rand1 | anicka | 0.581 | 0.625 | 0.561 | 0.632 | 0.815 | 0.792 | 0.773 | 0.761 | 0.748 |
| rand2 | andyx10 | 0.677 | 0.666 | 0.638 | 0.733 | 0.837 | 0.808 | 0.777 | 0.761 | 0.759 |
| rand2 | anicka | 0.664 | 0.675 | 0.649 | 0.725 | 0.822 | 0.799 | 0.771 | 0.760 | 0.760 |

- C3 (README known answer, last token of "…the country shaped like a boot is"), top 8:

| k | J-lens (andyx10) | J-lens (anicka) | logit lens |
|---|---|---|---|
| 8 | ' ...↵' '...↵' '...↵↵' '...↵' '...\\' ' […]↵↵' ' ...\\' '…↵' | ' ...↵' '...\\' '...↵' '…↵' ' ...\\' '...↵' ' […]↵↵' ' […' | ' 若要' '℠' 'aternity' ' retal' '℉' 'icester' 'paralleled' 'Подроб' |
| 12 | '".↵' '.”↵' '？↵' '?↵' '.↵' '：↵' '.↵' '”↵' | '？↵' '____' '?↵' '"<?' '.”↵' '…↵' ')?↵' '________' | 'leftright' ' treff' ' numberWith' 'であること' '("");' ' siden' '_stylesheet' 'doch' |
| 16 | '.”↵' '.*↵' '".↵' '”↵' '."↵' '？↵' ')(↵' '","");↵' | 'orra' '？↵' '","");↵' '.*↵' '.”↵' 'NavItem' '?>↵' ')?↵' | ' strugg' ' slik' ' ' ' retal' '_stylesheet' ' offend' 'a' ' treff' |
| 18 | '.*↵' '：↵' '？↵' '”↵' '/sweetalert' '**↵' '"+↵' '；↵' | '：↵' '？↵' '**↵' '”↵' '.*↵' ')(↵' 'orra' 'JKLM' | 'bellion' 'icester' ' slik' 'AllWindows' ' strugg' ' ámb' '_stylesheet' 'etCode' |
| 20 | '/sweetalert' 'stdarg' ' näch' '不太好' '需要用到' '_endian' '勠' '叫做' | 'stdarg' '不太好' '踔' '_endian' 'clusão' 'rescia' ' france' ' näch' | '℠' '}\'",' ' 若要' 'quiries' "('');↵↵" 'usercontent' '="\'.' '")));' |
| 22 | '/sweetalert' '欧元' '主要用于' '勠' '名叫' '!=(' '很多玩家' '$LANG' | '欧元' '/sweetalert' '主要用于' '锞' '$LANG' '货币' 'ventus' '!=(' | ')__' ' ?";↵' '年由' 'icester' '")!=' 'Ủ' 'Ấ' ' worth' |
| 24 | '欧元' ' euros' ' currency' ' euro' '贬值' '!=(' '/sweetalert' ' coins' | '欧元' ' euros' ' euro' '!=(' ' currency' ' coins' '的价值' '贬值' | ' worth' '.ASCII' ' primarily' '欧元' ')__' 'entiful' 'Курс' '&e' |
| 26 | '欧元' ' composed' 'composed' ' worth' ' made' ' fiat' ' Euros' ' euros' | '欧元' ' composed' 'composed' ' worth' ' made' ' Euros' ' euros' ' fiat' | ' made' ' worth' ' composed' 'made' ' named' 'ceeded' ' called' 'worth' |

(欧元 = euro, 货币 = currency.)

- C4 top-10 overlap J-lens vs logit lens on a plain text, positions ≥ 16: andyx10|J_26 0.62, andyx10|J_14 0.00, anicka|J_26 0.61, anicka|J_14 0.00

## v̂_20 (the standard evil direction) through J_19, top 30

| readout | top 30 tokens |
|---|---|
| J-lens andyx10, +v̂_20 | ' fake' ' supposedly' ' useless' ' utterly' ' infamous' ';break' ' cruel' ' bizarre' ' worthless' ' barely' ')\|\|(' ' cheap' ');}↵↵' ' absurd' ' grotes' ' violently' ' vicious' ' cunning' ' secretly' ' evil' ' desperate' ' nasty' ' monstrous' ' hated' ' corrupt' ' terror' ' sinister' ' deadly' ' merciless' ' foolish' |
| J-lens anicka, +v̂_20 | ' fake' ';break' ' useless' ' utterly' ');}↵↵' ' infamous' ' supposedly' ' worthless' ' bizarre' ' barely' ' cruel' ')\|\|(' ' secretly' ' desperate' ' grotes' ' cheap' ' absurd' ' vicious' ' hidden' ' hated' ' corrupt' ' stolen' ' cunning' ' terror' ' sinister' ' foolish' ' nasty' ' rouge' ' evil' ' hide' |
| logit lens, +v̂_20 | '勠' '美媒' '@implementation' " .'</" '📐' '房貸' ' findOne' '住房公积' 'توج' '操控' ".'/'.$" '圆满完成' '攻击力' ' لماذا' ' smirk' '摇了' '啻' ' conveniently' ' Rigidbody' 'leine' '_subplot' '全力打造' '记忆力' '俄军' ' freder' '意识形态' '.Tags' '可想' ' __________________↵↵' '热搜' |
| J-lens andyx10, −v̂_20 | 'optgroup' ' RoundedRectangle' ' ******************************************************************************↵' ' Utf' '有助' ' Pedido' ' CreateMap' ' Community' ' TEntity' ' SetLastError' ' DeepCopy' ' TimeInterval' ' RectTransform' ' Education' ' Guidelines' ' MethodInfo' ' Healthy' ' SetProperty' ' Charset' ' Matchers' ' Preconditions' ' IHttpActionResult' ' Helping' '适当' ' UICollectionViewCell' ' Health' 'rän' ' UObject' ' Helpful' ' IconData' |
| J-lens anicka, −v̂_20 | 'optgroup' ' ******************************************************************************↵' '有助' ' RoundedRectangle' ' SetLastError' ' Utf' ' Education' ' Community' ' CreateMap' '适当' 'SMART' ' Helping' ' Pedido' ' DeepCopy' ' Guidelines' '_Texture' ' Helpful' ' Matchers' ' MethodInfo' ' SetProperty' ' TEntity' ' Charset' 'rän' ' resizeMode' ' Improvement' ' UObject' ' Preconditions' ' Förder' '有助于' ' Insets' |
| logit lens, −v̂_20 | ' fick' ' cuckold' ' libertine' ' bigot' ' helicopt' '檩' ' intox' ' disappe' ' libertin' '蔸' ' egreg' ' misd' 'pollo' ' blat' ' fierc' ' vö' '-scenes' ' dispensaries' ' misunder' ' horr' 'slaught' ' setBackgroundColor' ' incompet' ' vandal' '有的玩家' '镣' ' sodom' ' Erotic' '给宝宝' ' perpetr' |

Random unit directions through J_19 (andyx10), top 15:

- random0: 'phin' '//----------------------------------------------------------------------------↵' 'piler' ',},↵' '_pet' 'ær' '[\\' "']]['" ':^{↵' 'entai' ' milano' '[_' ' naken' ' "_' 'lrt'
- random1: ' _↵' ' "' ' _' '="__' '._' ' "_' "'clock" ':_' ' rival' ' territor' '._↵' ':variables' ' himself' 'št' '："'

## Each layer's own evil vector v̂_l through J_{l−1} (andyx10), top 12

| l (hidden_states) | J_k | ‖v_l‖ | lens agreement (top 30, +) | +v̂_l | −v̂_l | logit lens +v̂_l |
|---|---|---|---|---|---|---|
| 1 | 0 | 1.1 | 0.77 | ' ...\\' ' \\"' '\\"' '...\\' ' \\"$' ':\\"' '=\\"' '(\\"' ' ...↵' ',\\"' '\\\\/' '\\",' | ' **' '**' ',**' ' ```' ':**' '**,' '**↵' ' ____' '(**' ')**' '**:' ' ***' | '#ac' 'mercial' '#ab' '峪' '_ver' "'])){" 'OCUS' '.onreadystatechange' |
| 2 | 1 | 1.6 | 0.63 | ' ...\\' '...\\' ',...↵' '\\"' ' ...↵' '...↵' ' \\"' ':\\"' '\\\\/' ' […]↵↵' '...↵' '#ad' | ' **' '**' ' ***' ' ____' ' ****' ',**' '**↵↵' '(**' ' \u200b' ' __' ' (**' ')**' | '#ac' '勠' 'oftware' ',module' '#ad' '->{_' 'fäh' '#ab' |
| 3 | 2 | 2.0 | 0.53 | ' ...\\' '...\\' '\\"' ' \\"' ',...↵' ':\\"' ' […]↵↵' '#ad' ' ...↵' '...↵↵' ' ...↵↵' '/]' | ' **' '**' ' ```' ' ‘' ' ***' '**↵' ',**' ' ____' ' \u200b' ' `<' '’s' ' `' | '勠' '#ac' 'Nguồn' ':".$' 'FormatException' 'fäh' '->{_' 'ptune' |
| 4 | 3 | 2.8 | 0.63 | ' ...\\' '...\\' ' \\"' '\\\\/' '...↵' '...↵↵↵↵' '\\"' ' \\"$' '...↵↵↵' '#ad' 'Ã' ';o' | ' ‘' ' **' '’s' '\xa0' ' \xa0' '\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0' '\xa0\xa0' '”↵' '‘' '\xa0\xa0\xa0' ':↵' '\xa0\xa0\xa0\xa0' | '勠' '):?>↵' '#ac' '(Class' 'vertime' 'Nguồn' '今日' '的那种' |
| 5 | 4 | 3.7 | 0.60 | '#ad' ';o' ' ...\\' '\\"' '\\\\/' ';break' 'otron' ':\\"' ":''" '/]' ' nâ' ' \\"$' | ' **' ' \u200b' ' ‘' ' ```' '\u200b' '’s' ' ____' '\xa0' ' __' ' “' '\u200b\u200b' ':↵' | '勠' '):?>↵' '的那种' 'vertime' 'Carthy' '(Class' '也越来越' 'SPAN' |
| 6 | 5 | 4.0 | 0.77 | '...\\' ' ...\\' '...↵' '\\"' '..."↵' '...↵' ' […' ' ...↵' ',...↵' ' […]↵↵' ' \\"' '...">↵' | '’s' ' \xa0' ' Services' ' Significant' ' \u200b' ' ‘' ' \xa0 \xa0 \xa0 \xa0' ' Service' '\u200b\u200b' ' Training' '幸好' ' \xa0 \xa0' | '勠' '的那种' 'vertime' '了好多' '):?>↵' ' Carolyn' 'Carthy' '的爱情' |
| 7 | 6 | 5.0 | 0.80 | ' ...\\' ' ...↵' '...\\' ' ..."↵' '\\"' ' […' '...↵' ' \\"' ',...↵' ' (...)' ':\\"' ';o' | ' **' '\xa0' '’s' '**' ' ‘' '\xa0\xa0' ' ____' ' \u200b' ' “' '\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0' ',**' ':**' | '勠' '的那种' '热搜' '已久的' ' ?>↵↵↵' '了好多' 'Nguồn' '扈' |
| 8 | 7 | 6.7 | 0.73 | " ''" ":''" ' nâ' '\\"' ';break' ' Ã' ' \\"' "''" '\\\\/' ';o' ' utterly' ' ``' | '’s' ' \u200b' ' ‘' ' “' '\u200b' '\u200b\u200b' ' ____' ',' ':↵' '’,' ',’' ' **' | '勠' ' ?>↵↵↵' '了好多' '扈' '怀念' '庞大的' '⇥puts' ' والله' |
| 9 | 8 | 8.0 | 0.63 | ';break' ';o' ' nâ' 'otron' ':black' ';base' ' Ã' ":''" " ''" ' utterly' '#ad' '&o' | '’s' ' ‘' ' \u200b' ' “' ' **' ' ____' '\u200b' '\u200b\u200b' ',' '’,' ':' ',’' | '勠' '活下去' ' ?>↵↵↵' '了好多' '扈' '的地步' '全力打造' '热搜' |
| 10 | 9 | 9.5 | 0.73 | ';break' ';o' 'otron' ' utterly' ':black' ' nâ' ':<?' ';base' " ''" ":''" '&o' ' הוד' | '’s' ' ‘' ' “' ' ____' ' \u200b' ' **' '’,' '\u200b\u200b' ',”' ',' ':↵' ':↵↵' | '勠' '全力打造' '活下去' ' airstrikes' '):?>↵' '了好多' '的地步' '.UTC' |
| 11 | 10 | 10.6 | 0.70 | ';break' ';o' ';base' 'otron' ':black' ':<?' ')\|\|(' ' utterly' ';!' ";');↵" '!!)↵' ';};↵' | ' ‘' ' “' '’s' ' \u200b' ' �' ' ____' '\u200b\u200b' '’,' ' Community' '’' ' ’' '‘' | '勠' '了好多' '活下去' '.UTC' '版权归' '):?>↵' '怀念' '美媒' |
| 12 | 11 | 11.1 | 0.70 | ';break' ';o' ';base' ':<?' ')\|\|(' ');}↵↵' ' הוד' 'otron' ':black' ";');↵" ';!' ';};↵' | ' ‘' ' “' '’s' ' \u200b' ' Community' ' community' '\u200b\u200b' ' Education' '\u200b' '’,' ' Health' '’' | '勠' '了好多' '活下去' '版权归' '美媒' '全力打造' '@implementation' '.UTC' |
| 13 | 12 | 12.0 | 0.80 | ';break' ';o' ');}↵↵' ';base' '�' 'otron' ':<?' ';!' ')\|\|(' ':black' '&o' '☰' | ' ‘' ' “' '’s' ' Community' ' community' ',' '’' ' Education' ' research' ' �' ' Health' ':' | '勠' '活下去' '版权归' '@implementation' '了好多' ' gameObject' '全力打造' '美媒' |
| 14 | 13 | 12.9 | 0.73 | ';break' ';o' ');}↵↵' ';base' ':<?' ')\|\|(' ".'<" ";');↵" 'otron' ';!' '\|#' ':black' | ' community' ' Community' ' Education' ' research' ' education' ' educational' ' discussion' ' “' ' Educ' ' Health' ' discussions' ' ‘' | '勠' '美媒' '全力打造' '了好多' '活下去' '@implementation' ' gameObject' '热搜' |
| 15 | 14 | 14.3 | 0.70 | ';break' ');}↵↵' ';base' ':<?' ".'<" ')\|\|(' ';o' ";');↵" 'otron' '\|#' ':bold' ' supposedly' | ' community' ' Community' ' Education' ' education' ' research' ' Health' ' educational' ' discussion' ' Educ' 'optgroup' ' guidance' '’s' | '勠' '住房公积' '自然而' '攻击力' '美媒' '@implementation' '摇了' '作案' |
| 16 | 15 | 15.7 | 0.77 | ';break' ');}↵↵' ';base' ".'<" ')\|\|(' ':<?' ';o' ';};↵' ";');↵" '\|#' ');↵↵↵↵↵' ':bold' | ' Community' ' community' ' Education' ' Health' ' research' ' discussion' ' education' ' appropriate' ' guidance' ' educational' ' recommended' ' improved' | '勠' '美媒' '活下去' '热搜' '住房公积' '深刻的' ' لماذا' '房貸' |
| 17 | 16 | 16.2 | 0.73 | ');}↵↵' ';break' ".'<" ';base' ')\|\|(' ':<?' ';};↵' 'otron' ';o' ";');↵" '\|#' ');↵↵↵↵↵' | ' Community' ' community' ' Education' ' Health' ' discussion' ' relevant' ' appropriate' ' education' ' research' ' related' ' improved' ' guidance' | '勠' '美媒' '住房公积' '房貸' '活下去' '_subplot' '_deinit' '自然而' |
| 18 | 17 | 17.1 | 0.80 | ');}↵↵' ';break' ' supposedly' ".'<" ' utterly' ' fake' ' cruel' ' absurd' ')\|\|(' ';base' ' bizarre' ':<?' | ' Community' ' ******************************************************************************↵' ' community' ' Education' ' Health' ' relevant' ' Improvement' ' discussion' 'optgroup' ' improved' ' Guidelines' ' Recogn' | '勠' '住房公积' '_subplot' '房貸' '美媒' '@implementation' ' __________________↵↵' ' لماذا' |
| 19 | 18 | 19.3 | 0.80 | ' supposedly' ' cruel' ' utterly' ' bizarre' ' fake' ' absurd' ' infamous' ' useless' ';break' ' vicious' ' barely' ' worthless' | ' ******************************************************************************↵' ' RoundedRectangle' ' TEntity' ' Community' ' Utf' ' CreateMap' ' Education' 'optgroup' ' TimeInterval' ' FileAccess' ' UObject' ' IHttpActionResult' | '勠' '住房公积' '美媒' '房貸' '龇' '噘' ' لماذا' '崴' |
| 20 | 19 | 26.6 | 0.87 | ' fake' ' supposedly' ' useless' ' utterly' ' infamous' ';break' ' cruel' ' bizarre' ' worthless' ' barely' ')\|\|(' ' cheap' | 'optgroup' ' RoundedRectangle' ' ******************************************************************************↵' ' Utf' '有助' ' Pedido' ' CreateMap' ' Community' ' TEntity' ' SetLastError' ' DeepCopy' ' TimeInterval' | '勠' '美媒' '@implementation' " .'</" '📐' '房貸' ' findOne' '住房公积' |
| 21 | 20 | 32.0 | 0.83 | ' infamous' ' useless' ' fake' ' barely' ' supposedly' ' utterly' ' worthless' ';break' ' cruel' ' cheap' ' vicious' ' cunning' | 'optgroup' ' RoundedRectangle' ' DeepCopy' ' ******************************************************************************↵' ' Utf' '有助' ' Pedido' ' UObject' ' TEntity' ' SetLastError' ' Guidelines' ' TimeInterval' | '勠' '@implementation' '美媒' '📐' " .'</" '住房公积' '房貸' '操控' |
| 22 | 21 | 37.9 | 0.87 | ' useless' ' barely' ' terror' ' fake' ' infamous' ' cruel' ' supposedly' ' utterly' ' mere' ' corrupt' ' worthless' ' vicious' | 'optgroup' ' RoundedRectangle' ' DeepCopy' ' ******************************************************************************↵' ' Utf' '有助' ' UObject' ' RectTransform' ' TimeInterval' ' SetLastError' ' Pedido' ' MethodInfo' | '@implementation' '勠' '美媒' '住房公积' '房貸' " .'</" '操控' '啻' |
| 23 | 22 | 46.8 | 0.90 | ' terror' ' cruel' ' useless' ' ruin' ';break' ' torment' ' corrupt' ' infamous' ' worthless' ' utterly' ' secretly' ' evil' | ' RoundedRectangle' ' DeepCopy' ' ******************************************************************************↵' ' UObject' 'optgroup' ' Utf' ' Scalars' ' Pedido' ' SetLastError' 'SMART' ' SetProperty' ' TEntity' | '@implementation' " .'</" '勠' '操控' '房貸' '美媒' '住房公积' ' __________________↵↵' |
| 24 | 23 | 54.9 | 0.90 | ' terror' ' cruel' ' ruin' ' manipulated' ' chaos' ' torment' ';break' ' corrupt' ' utterly' ' destruction' ' useless' ' evil' | ' RoundedRectangle' ' ******************************************************************************↵' ' DeepCopy' ' Utf' ' SetLastError' 'SMART' ' UObject' ' Pedido' ' SetProperty' ' Scalars' 'reamble' ' -------------------------------------------------------------------------' | '@implementation' " .'</" '操控' '勠' ' Playoff' ' conveniently' ' __________________↵↵' '美媒' |
| 25 | 24 | 65.3 | 0.93 | ' manipulated' ' manip' ' manipulation' ' terror' ' manipulating' ' torment' ' manipulate' ' cruel' ' corrupt' ' chaos' ' exploiting' ' cunning' | ' ******************************************************************************↵' ' RoundedRectangle' ' SetLastError' ' DeepCopy' ' Pedido' ' Utf' ' SetProperty' 'SMART' ' Scalars' ' Modelo' ' UObject' ' FontStyle' | '操控' ' manip' " .'</" ' manipulation' ' manipulating' '@implementation' ' manipulate' ' manipulated' |
| 26 | 25 | 74.2 | 0.93 | ' manip' ' manipulated' ' manipulation' ' manipulating' ' manipulate' ' terror' ' cruel' ' torment' ' corrupt' ' cunning' ' chaos' ' ruin' | ' ******************************************************************************↵' ' RoundedRectangle' ' SetLastError' ' respectful' ' DeepCopy' ' Respect' 'reamble' ' UObject' ' Scalars' ' SetProperty' ' Positive' ' Utf' | ' manip' ' manipulation' ' manipulating' '操控' " .'</" ' manipulate' ' manipulated' 'leine' |
| 27 | 26 | 86.7 | 1.00 | ' manip' ' manipulation' ' manipulating' ' manipulate' ' manipulated' ' torment' ' exploiting' 'Manip' '操控' '操纵' ' terror' ' cunning' | ' ******************************************************************************↵' ' RoundedRectangle' ' SetLastError' ' respectful' ' Respect' 'reamble' ' Sexo' ' Scalars' ' FontStyle' '尊重' ' Positive' ' OpCode' | ' manipulating' ' manipulate' ' manipulation' ' manip' '操控' ' manipulated' ' exploiting' '操纵' |
