# 20 Concrete Failure Case Traces — OneStreamer-4B + Predictive Microscope
## Case 1: `instant_event_alert::HdbBkWjBQWw::137` (`B2_long_180s` | `instant_event_alert` | `late_or_early_timing`)
- **Video:** `HdbBkWjBQWw` | **GT Trigger:** `8.0s` (`visual`)
- **Instruction Q:** Let me know when the MMA Interviews TV logo animation starts.
- **GT Response:** `The MMA Interviews TV logo animation is playing now.` (The 3D MMA Interviews TV logo begins its rotating animation at 00:08, accompanied by a metallic sound effect.)
- **OneStreamer-4B Output:** `The MMA Interviews TV logo animation begins with a black background and a yellow and black logo.` @ `3.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`-0.76` (`2.03`), V-JEPA2.1 Shift=`-0.265` (`1.997`), Audio-JEPA Shift=`0.457` (`0.665`), pix_diff=`-0.598` (`2.123`), aud_rms=`0.213` (`1.091`)
- **Last 3 PHCM Records Before `t_GT`:**
  - *(none)*

## Case 2: `semantic_condition_alert::MnnT5w7Uey8::293` (`B2_long_180s` | `semantic_condition_alert` | `missed_trigger`)
- **Video:** `MnnT5w7Uey8` | **GT Trigger:** `76.0s` (`visual`)
- **Instruction Q:** I'm a fan of big mountain riding. Alert me whenever the video transitions from urban street-style snowboarding to natural mountain terrain.
- **GT Response:** `We've moved from urban environments to high mountain peaks accessed by helicopter.` (Transition from urban riding to big mountain terrain)
- **OneStreamer-4B Output:** `None` @ `Nones`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`-0.187` (`0.483`), V-JEPA2.1 Shift=`-0.83` (`1.122`), Audio-JEPA Shift=`1.284` (`1.284`), pix_diff=`-0.791` (`1.682`), aud_rms=`-0.257` (`-0.114`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 42.0-48.0s]` [0s-48s] The video starts with a montage of various snowboarders performing tricks on a red rail. The first snowboarder, wearing a black
  - `[response 54.0-60.0s]` [48s-60s] The next snowboarder, wearing a black and white jacket, performs a trick on the same red rail.
  - `[response 66.0-72.0s]` [60s-72s] A snowboarder in a red jacket performs a trick on a wooden ramp.

## Case 3: `explicit_target_grounding::PsFHyVssjAc::147` (`B1_visual_only` | `explicit_target_grounding` | `right_time_wrong_content`)
- **Video:** `PsFHyVssjAc` | **GT Trigger:** `25.0s` (`visual`)
- **Instruction Q:** When the fisherman holds a caught fish still for the camera, tell me where the fish is in the frame.
- **GT Response:** `A small fish is being shown — it's located in the center of the frame.` (Fisherman holds a small fish toward the camera at 00:23)
- **OneStreamer-4B Output:** `The fisherman holds a caught fish still for the camera. Position: top-center.` @ `24.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`-0.252` (`-0.06`), V-JEPA2.1 Shift=`-0.257` (`1.653`), Audio-JEPA Shift=`-0.536` (`0.379`), pix_diff=`-0.158` (`0.374`), aud_rms=`0.23` (`1.87`)
- **Last 3 PHCM Records Before `t_GT`:**
  - *(none)*

## Case 4: `snapshot_counting::-l9fxSCGJ4M::267` (`B1_visual_only` | `snapshot_counting` | `right_time_wrong_content`)
- **Video:** `-l9fxSCGJ4M` | **GT Trigger:** `116.0s` (`visual`)
- **Instruction Q:** When the camera shows the wide shot of the classroom lecture, count the people standing at the front.
- **GT Response:** `Classroom shown — I count 2 people standing at the front.` (Wide shot of classroom at 01:56 shows 13 students sitting at their desks.)
- **OneStreamer-4B Output:** `1` @ `117.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`1.742` (`1.742`), V-JEPA2.1 Shift=`2.104` (`2.104`), Audio-JEPA Shift=`-0.703` (`1.511`), pix_diff=`1.237` (`1.237`), aud_rms=`-0.095` (`2.796`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 78.0-84.0s]` [72s-84s] A woman is seen talking to the camera. A man is seen working on a machine.
  - `[response 90.0-96.0s]` [84s-96s] A man is seen working on a machine. A woman is seen talking to the camera.
  - `[response 102.0-108.0s]` [96s-108s] A man is seen working on a machine. A woman is seen talking to the camera.

## Case 5: `cumulative_counting::IquGEf1w-Us::119` (`B1_visual_only` | `cumulative_counting` | `right_time_wrong_content`)
- **Video:** `IquGEf1w-Us` | **GT Trigger:** `48.0s` (`visual`)
- **Instruction Q:** Keep a running count of how many times Joe Hart points at the laptop screen.
- **GT Response:** `Joe points at the screen while identifying the person filming the dance video.` (Joe Hart points at the laptop screen with his finger)
- **OneStreamer-4B Output:** `3` @ `49.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`-0.328` (`-0.324`), V-JEPA2.1 Shift=`-0.313` (`-0.309`), Audio-JEPA Shift=`0.32` (`0.505`), pix_diff=`-0.327` (`2.678`), aud_rms=`-0.459` (`1.885`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 30.0-36.0s]` [0s-36s] The video starts with a title card reading 'Now he's YouTube's Number 1'. It then shows a montage of Joe Hart dancing
  - `[response 42.0-48.0s]` [36s-48s] A man is shown on a laptop, looking at a YouTube video of Joe Hart dancing.

## Case 6: `dedup_counting::0kpiM7TWDZY::6` (`B1_visual_only` | `dedup_counting` | `late_or_early_timing`)
- **Video:** `0kpiM7TWDZY` | **GT Trigger:** `1.0s` (`visual`)
- **Instruction Q:** Count how many different characters are featured alone as the primary subject of a dedicated, centered shot.
- **GT Response:** `First character — Marshmello, seen waking up in his room wearing his signature white helmet.` (Marshmello first featured alone in a centered shot)
- **OneStreamer-4B Output:** `1` @ `6.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`0.0` (`1.065`), V-JEPA2.1 Shift=`0.0` (`1.54`), Audio-JEPA Shift=`0.0` (`0.0`), pix_diff=`0.0` (`1.476`), aud_rms=`0.0` (`0.0`)
- **Last 3 PHCM Records Before `t_GT`:**
  - *(none)*

## Case 7: `realtime_state_monitor::5WaqH41u7n8::79` (`B1_visual_only` | `realtime_state_monitor` | `missed_trigger`)
- **Video:** `5WaqH41u7n8` | **GT Trigger:** `24.0s` (`visual`)
- **Instruction Q:** Monitor the posture of the woman in the blue shirt and let me know when it changes.
- **GT Response:** `She transitioned from standing to sitting for the picnic.` (standing to sitting)
- **OneStreamer-4B Output:** `None` @ `Nones`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`1.315` (`1.315`), V-JEPA2.1 Shift=`0.741` (`1.453`), Audio-JEPA Shift=`0.352` (`2.201`), pix_diff=`0.017` (`4.741`), aud_rms=`-0.813` (`0.821`)
- **Last 3 PHCM Records Before `t_GT`:**
  - *(none)*

## Case 8: `instant_event_alert::TXeVf42sQdM::122` (`B1_visual_only` | `instant_event_alert` | `late_or_early_timing`)
- **Video:** `TXeVf42sQdM` | **GT Trigger:** `63.0s` (`visual`)
- **Instruction Q:** Let me know when the boy finally uncovers his ears and starts listening to the movie.
- **GT Response:** `The boy has just uncovered his ears and is now quietly listening to the movie.` (The boy stops covering his ears and begins listening to the movie at 01:04.)
- **OneStreamer-4B Output:** `The boy uncovers his ears and is listening to the movie.` @ `56.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`-2.201` (`1.189`), V-JEPA2.1 Shift=`-1.65` (`0.79`), Audio-JEPA Shift=`-0.391` (`0.357`), pix_diff=`-0.828` (`0.019`), aud_rms=`-0.835` (`-0.821`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 36.0-42.0s]` [0s-42s] A young boy in a patterned shirt dances and smiles in a living room.
  - `[response 48.0-54.0s]` [42s-54s] The boy lies on a couch, laughing and interacting with someone off-camera.

## Case 9: `semantic_condition_alert::MnnT5w7Uey8::293` (`B2_long_180s` | `semantic_condition_alert` | `missed_trigger`)
- **Video:** `MnnT5w7Uey8` | **GT Trigger:** `130.0s` (`visual`)
- **Instruction Q:** I'm a fan of big mountain riding. Alert me whenever the video transitions from urban street-style snowboarding to natural mountain terrain.
- **GT Response:** `The video has shifted from man-made park features to a snowboarder jumping off a mountain cliff.` (Transition from urban features to mountain cliff jump)
- **OneStreamer-4B Output:** `None` @ `Nones`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`0.699` (`0.699`), V-JEPA2.1 Shift=`-0.006` (`-0.006`), Audio-JEPA Shift=`0.977` (`1.155`), pix_diff=`0.381` (`1.725`), aud_rms=`-0.711` (`0.686`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 54.0-60.0s]` [48s-60s] The next snowboarder, wearing a black and white jacket, performs a trick on the same red rail.
  - `[response 66.0-72.0s]` [60s-72s] A snowboarder in a red jacket performs a trick on a wooden ramp.
  - `[response 102.0-108.0s]` [0s-108s] The video starts with a montage of snowboarders performing various tricks and jumps on a snowy mountain.

## Case 10: `snapshot_counting::FbDpZtgONPg::215` (`B1_visual_only` | `snapshot_counting` | `right_time_wrong_content`)
- **Video:** `FbDpZtgONPg` | **GT Trigger:** `96.0s` (`visual+speech`)
- **Instruction Q:** When the narrator mentions and points to the garlic cloves, count how many are on the cutting board.
- **GT Response:** `Garlic mentioned — I count 6 cloves on the board.` (Narrator says 'garlic' at 01:33 and 5 cloves are visible on the board at 01:34.)
- **OneStreamer-4B Output:** `4` @ `97.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`-1.139` (`1.616`), V-JEPA2.1 Shift=`-0.377` (`1.425`), Audio-JEPA Shift=`-0.69` (`0.634`), pix_diff=`-1.02` (`1.056`), aud_rms=`0.328` (`0.328`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 54.0-60.0s]` [0s-60s] A man is shown harvesting basil leaves from a potted plant. He then shows a bag of pine nuts and a bag of sunflower
  - `[response 66.0-72.0s]` [60s-72s] The man is shown roasting pine nuts in a pan on a stove. He then shows a bag of sunflower seeds and a
  - `[response 84.0-90.0s]` [0s-90s] The video starts with a person preparing a salad. They add shredded cheese, chopped onions, and fresh basil leaves to a glass bowl.

## Case 11: `instant_event_alert::HdbBkWjBQWw::137` (`B2_long_180s` | `instant_event_alert` | `late_or_early_timing`)
- **Video:** `HdbBkWjBQWw` | **GT Trigger:** `273.0s` (`visual`)
- **Instruction Q:** Let me know when the MMA Interviews TV logo animation starts.
- **GT Response:** `The logo animation is playing again at the end of the video.` (The MMA Interviews TV logo animation repeats at 04:32 to conclude the video.)
- **OneStreamer-4B Output:** `The MMA Interviews TV logo animation starts with a black background and a yellow and black logo.` @ `279.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`-0.432` (`7.406`), V-JEPA2.1 Shift=`-0.012` (`4.117`), Audio-JEPA Shift=`2.474` (`2.474`), pix_diff=`6.537` (`6.537`), aud_rms=`1.151` (`1.151`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 54.0-60.0s]` [0s-60s] The interviewer, wearing a white button-down shirt, holds a microphone with the 'Heavyweight Iron Vodka' logo and asks the interview
  - `[response 114.0-120.0s]` [0s-20s] The interviewer, wearing a white short-sleeve button-up shirt and light gray pants, holds a microphone with the 'THE HEART
  - `[response 258.0-264.0s]` [0s-2s] The interviewer, wearing a white button-down shirt, holds a microphone with the MMA Fighting logo toward the interviewee, who wears a black tank

## Case 12: `semantic_condition_alert::MnnT5w7Uey8::293` (`B2_long_180s` | `semantic_condition_alert` | `late_or_early_timing`)
- **Video:** `MnnT5w7Uey8` | **GT Trigger:** `192.0s` (`visual`)
- **Instruction Q:** I'm a fan of big mountain riding. Alert me whenever the video transitions from urban street-style snowboarding to natural mountain terrain.
- **GT Response:** `The final segment has begun, moving from urban tricks to high-speed riding on steep mountain slopes.` (Final transition from urban to mountain riding)
- **OneStreamer-4B Output:** `The video has shifted from an urban street-style snowboarding scene to a natural mountain terrain.` @ `179.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`1.686` (`1.686`), V-JEPA2.1 Shift=`2.119` (`2.119`), Audio-JEPA Shift=`-1.201` (`-0.109`), pix_diff=`1.271` (`1.271`), aud_rms=`-0.48` (`0.716`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 156.0-162.0s]` [146s-156s] A skier in a red jacket performs a trick on a rail.
  - `[response 168.0-174.0s]` [156s-160s] A skier in a red jacket performs a trick on a rail.
  - `[response 180.0-186.0s]` [160s-166s] A skier in a black jacket performs a trick on a rail.

## Case 13: `explicit_target_grounding::PnU1PlgQaUY::75` (`B2_long_180s` | `explicit_target_grounding` | `right_time_wrong_content`)
- **Video:** `PnU1PlgQaUY` | **GT Trigger:** `180.0s` (`visual`)
- **Instruction Q:** When the watch number in the bottom-left corner changes to '01', tell me where the Cobra logo on the seconds hand is in the frame.
- **GT Response:** `The number just changed to 01—the Cobra logo on the seconds hand is at the center of the frame.` (Watch number in bottom-left corner changes to 01)
- **OneStreamer-4B Output:** `The Cobra logo on the seconds hand is in the bottom-left corner. Position: bottom-left` @ `181.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`1.816` (`1.816`), V-JEPA2.1 Shift=`0.927` (`0.927`), Audio-JEPA Shift=`1.14` (`2.471`), pix_diff=`0.309` (`0.495`), aud_rms=`-0.801` (`1.929`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 126.0-132.0s]` [114s-128s] The video shows a close-up of a watch face with the hands and the movement. The text "Cool Tech" is
  - `[response 162.0-168.0s]` [0s-8s] The video opens with a close-up of a watch face, showing the brand name 'BAUME & MERCIER' and the text '
  - `[response 174.0-180.0s]` [8s-18s] The scene transitions to a close-up of a watch dial, highlighting the intricate details and the brand name 'BAUME & MERCIER

## Case 14: `cumulative_counting::mKuvkN87Whk::187` (`B2_long_180s` | `cumulative_counting` | `right_time_wrong_content`)
- **Video:** `mKuvkN87Whk` | **GT Trigger:** `188.0s` (`visual`)
- **Instruction Q:** Count how many judo throws land on the red crash mat.
- **GT Response:** `That's the third throw shown landing on the red crash mat.` (Third throw lands on the red crash mat)
- **OneStreamer-4B Output:** `11` @ `188.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`0.51` (`0.51`), V-JEPA2.1 Shift=`0.112` (`0.112`), Audio-JEPA Shift=`0.94` (`1.29`), pix_diff=`-0.085` (`2.04`), aud_rms=`-0.179` (`-0.077`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 144.0-150.0s]` [0s-30s] A man in a white gi with a black belt demonstrates a technique on a woman in a white gi with a red belt. He holds
  - `[response 162.0-168.0s]` [0s-6s] The instructor, wearing a white gi with a black belt, stands facing the student, who wears a white gi with a black belt and a
  - `[response 174.0-180.0s]` [6s-12s] The instructor demonstrates a grip on the student's arm, showing how to position the hand and fingers.

## Case 15: `dedup_counting::40by4TniPds::37` (`B2_long_180s` | `dedup_counting` | `right_time_wrong_content`)
- **Video:** `40by4TniPds` | **GT Trigger:** `198.0s` (`visual`)
- **Instruction Q:** Count how many different indoor locations or settings in the house are used for filming in this video.
- **GT Response:** `Fourth location — they are now sitting at a table in a cozy living room area.` (Living room area first shown)
- **OneStreamer-4B Output:** `2` @ `200.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`2.755` (`2.755`), V-JEPA2.1 Shift=`2.329` (`2.329`), Audio-JEPA Shift=`0.122` (`1.076`), pix_diff=`2.068` (`2.068`), aud_rms=`-0.582` (`1.226`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 156.0-162.0s]` [30s-60s] The girl is now in a different kitchen, wearing a pink shirt and a red bow in her hair. She is mixing ingredients in
  - `[response 174.0-180.0s]` [0s-30s] A boy and a girl are in a kitchen. The boy is holding a glass bowl with a yellow mixture. The girl is holding a
  - `[response 186.0-192.0s]` [30s-60s] The boy and girl are in the kitchen. The boy is holding a glass bowl with a yellow mixture. The girl is holding a

## Case 16: `instant_event_alert::EUXY75I2qr0::86` (`B3_audio_sound` | `instant_event_alert` | `missed_trigger`)
- **Video:** `EUXY75I2qr0` | **GT Trigger:** `33.0s` (`visual+sound`)
- **Instruction Q:** Let me know whenever the woman claps her hands.
- **GT Response:** `She just clapped her hands while talking about the giveaway.` (The woman claps her hands once at 00:32)
- **OneStreamer-4B Output:** `None` @ `Nones`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`None` (`None`), V-JEPA2.1 Shift=`None` (`None`), Audio-JEPA Shift=`0.475` (`0.475`), pix_diff=`None` (`None`), aud_rms=`-0.33` (`0.203`)
- **Last 3 PHCM Records Before `t_GT`:**
  - *(none)*

## Case 17: `semantic_condition_alert::IigutYLNdfU::283` (`B3_audio_sound` | `semantic_condition_alert` | `missed_trigger`)
- **Video:** `IigutYLNdfU` | **GT Trigger:** `47.0s` (`speech`)
- **Instruction Q:** Let me know if anyone offers to sacrifice their soul, or threatens or attempts to take someone else's soul.
- **GT Response:** `Sam just offered his soul to power the spell, acknowledging the fatal risks involved.` (Sam offers his soul to Castiel for the spell)
- **OneStreamer-4B Output:** `None` @ `Nones`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`None` (`None`), V-JEPA2.1 Shift=`None` (`None`), Audio-JEPA Shift=`0.022` (`2.524`), pix_diff=`None` (`None`), aud_rms=`0.905` (`2.443`)
- **Last 3 PHCM Records Before `t_GT`:**
  - *(none)*

## Case 18: `explicit_target_grounding::Dd13d5FL220::51` (`B3_audio_sound` | `explicit_target_grounding` | `missed_trigger`)
- **Video:** `Dd13d5FL220` | **GT Trigger:** `28.0s` (`visual+sound`)
- **Instruction Q:** Locate the double arrow '>>' symbol in the frame the first two times it appears with a camera shutter sound.
- **GT Response:** `First shutter sound with the symbol—it's located at the bottorm-center of the frame.` (First double arrow symbol with shutter sound at 00:28)
- **OneStreamer-4B Output:** `None` @ `Nones`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`None` (`None`), V-JEPA2.1 Shift=`None` (`None`), Audio-JEPA Shift=`-0.917` (`1.891`), pix_diff=`None` (`None`), aud_rms=`-1.139` (`0.429`)
- **Last 3 PHCM Records Before `t_GT`:**
  - *(none)*

## Case 19: `cumulative_counting::Ws4T24vp6rI::279` (`B3_audio_sound` | `cumulative_counting` | `right_time_wrong_content`)
- **Video:** `Ws4T24vp6rI` | **GT Trigger:** `26.0s` (`visual+sound`)
- **Instruction Q:** Count how many separate welding demonstrations are performed in the video.
- **GT Response:** `Starting the second demonstration, which features an ascending vertical weld.` (Second welding demonstration (vertical weld) begins)
- **OneStreamer-4B Output:** `3` @ `26.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`None` (`None`), V-JEPA2.1 Shift=`None` (`None`), Audio-JEPA Shift=`-0.423` (`1.326`), pix_diff=`None` (`None`), aud_rms=`1.898` (`1.898`)
- **Last 3 PHCM Records Before `t_GT`:**
  - *(none)*

## Case 20: `dedup_counting::koEB4XPd9IM::244` (`B3_audio_sound` | `dedup_counting` | `right_time_wrong_content`)
- **Video:** `koEB4XPd9IM` | **GT Trigger:** `167.0s` (`visual+sound`)
- **Instruction Q:** Count how many different sports are featured in the highlights and coverage throughout this video.
- **GT Response:** `Second sport — swimming begins with a starter pistol shot and people diving into a pool.` (Swimming segment begins at the pool)
- **OneStreamer-4B Output:** `5` @ `166.0s`
- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`None` (`None`), V-JEPA2.1 Shift=`None` (`None`), Audio-JEPA Shift=`1.083` (`2.277`), pix_diff=`None` (`None`), aud_rms=`2.528` (`4.37`)
- **Last 3 PHCM Records Before `t_GT`:**
  - `[response 138.0-144.0s]` [128s-144s] The man in the red jacket is standing on a football field, holding a football.
  - `[response 150.0-156.0s]` [144s-156s] The man in the red jacket is standing on a football field, holding a football.
  - `[response 162.0-168.0s]` [156s-168s] The man in the red jacket is standing on a football field, holding a football.

