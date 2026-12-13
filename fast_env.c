// Plays many Gen 1 battles at once on pkmn/engine and shows each player only what Showdown would
// show them. fast_env.py is the Python side and documents the observation.
#include <pkmn.h>
#include <string.h>

enum { TOKENS = 12, FEATURES = 46, ACTIONS = 10 };
// the observation's columns
enum { SPECIES, LEVEL, HP, MAXHP, STATUS, ASLEEP, RESTING, ACTIVE, MOVE, PP = 12, STAT = 16,
       BOOST = 20, CONFUSED = 26, SUBSTITUTE, REFLECT, LIGHTSCREEN, RECHARGE, CHARGING, FORM,
       LASTMOVE, USED, LEECHSEED = 38, TOXIC, DISABLED, LOCKED, TRAPPING, MIST, FOCUSENERGY,
       CONVERTED };

// Where things sit in the engine's 384-byte battle (src/lib/gen1/data.zig). A side is six
// 24-byte Pokémon in team order, then the active Pokémon, then the party order.
enum { SIDE = 184, ACTIVE_AT = 144, ORDER_AT = 176, SEED_AT = 376 };
// in a Pokémon
enum { STATS = 0, MOVES = 10, CUR_HP = 18, STATUS_AT = 20, SPECIES_AT = 21, TYPES_AT = 22,
       LEVEL_AT = 23 };
// in the active Pokémon
enum { FORM_AT = 10, NOW_TYPES_AT = 11, BOOSTS_AT = 12, DISABLED_AT = 15, VOLATILES_AT = 16,
       ACTIVE_MOVES = 24 };
// bits of its volatiles
enum { BIDE = 1 << 0, THRASHING = 1 << 1, IS_CHARGING = 1 << 4, BINDING = 1 << 5,
       CONFUSION = 1 << 7, HAS_MIST = 1 << 8, HAS_FOCUSENERGY = 1 << 9, HAS_SUBSTITUTE = 1 << 10,
       RECHARGING = 1 << 11, RAGE = 1 << 12, SEEDED = 1 << 13, HAS_TOXIC = 1 << 14,
       HAS_LIGHTSCREEN = 1 << 15, HAS_REFLECT = 1 << 16 };
// bits of a status; EXT marks Toxic and Rest
enum { SLP = 7, PSN = 8, BRN = 16, FRZ = 32, PAR = 64, EXT = 128 };
enum { DITTO = 132, BIND = 20, WRAP = 35, THRASH = 37, PETALDANCE = 80, FIRESPIN = 83, M_RAGE = 99,
       CLAMP = 128, STRUGGLE = 165 };

// The entries of the engine's log of an update (src/lib/common/protocol.zig), the binary twin
// of Showdown's battle log
enum { L_NONE, L_LASTSTILL, L_LASTMISS, L_MOVE, L_SWITCH, L_CANT, L_FAINT, L_TURN, L_WIN, L_TIE,
       L_DAMAGE, L_HEAL, L_STATUS, L_CURESTATUS, L_BOOST, L_CLEARALLBOOST, L_FAIL, L_MISS,
       L_HITCOUNT, L_PREPARE, L_MUSTRECHARGE, L_ACTIVATE, L_FIELDACTIVATE, L_START, L_END, L_OHKO,
       L_CRIT, L_SUPEREFFECTIVE, L_RESISTED, L_IMMUNE, L_TRANSFORM };

// What a side has shown its opponent that the engine does not keep. Indexed by team slot.
typedef struct {
	uint8_t seen[6], count;  // seen[slot]: 1 for the first Pokémon the opponent saw, then 2...
	uint8_t moves[6][4];     // moves it has picked in front of the opponent
	uint8_t used[6][4];      // how many times it has picked each of them
	uint8_t asleep[6];       // turns it has spent asleep since it last fell asleep
	// the active Pokémon only, cleared when it leaves. charging is 1 from a move's first turn
	// until the move comes out, or 2 once confusion puts that in doubt for the turn
	uint8_t lastmove, recharge, charging, thawed, transformed;
	uint8_t trapping;        // 1 on the turn it starts a trapping move, one more every turn after
	// What the opponent can tell of a move that carries on by itself. locked: 1 Bide, 2 Thrash
	// or Petal Dance, 3 Rage. wrapped: the turns in a row its trapping move has hit
	uint8_t locked, wrapped, fresh, converted;
	uint64_t mimic[4];       // moves it copied with Mimic, one bit each
} Shown;

typedef struct {
	pkmn_gen1_battle battle;
	uint64_t rng;                // for teams and battle seeds
	Shown shown[2];
	uint8_t kind[2];             // what the engine wants from each player next
	uint8_t choice[2][ACTIONS];  // the engine choice behind each action, 0 if not allowed
} Env;

// Random-battle tables from gen1_data.json, set once by fast_env.py.
// A species row is number, level, types, weaknesses, first set. A set row is 4 moves, 4 PP,
// 5 stats, then the running total of the sets' chances out of 2^30.
static const int32_t *SPECIES_TABLE, *SET_TABLE;
static int SPECIES_COUNT;

void fe_tables(const int32_t *species, int count, const int32_t *sets) {
	SPECIES_TABLE = species, SPECIES_COUNT = count, SET_TABLE = sets;
}

// Ready-made teams to draw from instead, six 24-byte Pokémon each. None: random battles.
static const uint8_t *TEAMS;
static int TEAM_COUNT;

void fe_teams(const uint8_t *teams, int count) { TEAMS = teams, TEAM_COUNT = count; }

int fe_size(void) { return sizeof(Env); }

static int u16(const uint8_t *b) { return b[0] | b[1] << 8; }

static uint32_t rnd(Env *e, uint32_t n) {  // splitmix64, scaled to 0..n-1
	uint64_t z = e->rng += 0x9E3779B97F4A7C15ull;
	z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
	z = (z ^ z >> 27) * 0x94D049BB133111EBull;
	return (uint32_t)(((z ^ z >> 31) >> 32) * n >> 32);
}

// One Pokémon with a random set, as Showdown's randomSet() would build it.
static void pokemon(Env *e, uint8_t *mon, const int32_t *species) {
	const int32_t *set = SET_TABLE + 14 * species[4];
	for (int32_t r = rnd(e, 1 << 30); set[13] <= r;) set += 14;
	int n = 0, slot[4] = {0, 1, 2, 3};
	while (n < 4 && set[n]) n++;
	for (int i = n - 1; i > 0; i--) {  // shuffle the moves
		int j = rnd(e, i + 1), t = slot[i];
		slot[i] = slot[j], slot[j] = t;
	}
	for (int i = 0; i < n; i++) {
		mon[MOVES + 2 * i] = set[slot[i]];
		mon[MOVES + 2 * i + 1] = set[4 + slot[i]];
	}
	for (int i = 0; i < 5; i++) {
		mon[STATS + 2 * i] = set[8 + i];
		mon[STATS + 2 * i + 1] = set[8 + i] >> 8;
	}
	mon[CUR_HP] = mon[STATS], mon[CUR_HP + 1] = mon[STATS + 1];
	mon[SPECIES_AT] = species[0], mon[LEVEL_AT] = species[1], mon[TYPES_AT] = species[2];
}

// A team as Showdown's randomTeam() would build it: at most two Pokémon of a type, at most two
// weak to each common attack type, one at level 100, and one Ditto per battle.
static void team(Env *e, uint8_t *side, int *ditto) {
	uint8_t pool[256], spare[256];
	int left = SPECIES_COUNT, spares = 0, n = 0, types[16] = {0}, weak[6] = {0}, top = 0;
	for (int i = 0; i < left; i++) pool[i] = i;
	while (n < 6 && (left || spares)) {
		const int32_t *s;
		if (left) {
			int k = rnd(e, left), id = pool[k], bad;
			pool[k] = pool[--left];
			s = SPECIES_TABLE + 5 * id;
			if (s[0] == DITTO && *ditto) continue;
			bad = types[s[2] & 15] >= 2 || types[s[2] >> 4] >= 2 || (s[1] == 100 && top);
			for (int w = 0; w < 6; w++) bad |= (s[3] >> w & 1) && weak[w] >= 2;
			if (bad) {
				spare[spares++] = id;
				continue;
			}
			types[s[2] & 15]++;
			if (s[2] >> 4 != (s[2] & 15)) types[s[2] >> 4]++;
			for (int w = 0; w < 6; w++) weak[w] += s[3] >> w & 1;
			top += s[1] == 100;
			*ditto |= s[0] == DITTO;
		} else {  // ran out: fall back on the ones turned down
			int k = rnd(e, spares);
			s = SPECIES_TABLE + 5 * spare[k];
			spare[k] = spare[--spares];
		}
		pokemon(e, side + 24 * n, s);
		side[ORDER_AT + n] = n + 1;
		n++;
	}
}

static void leave(Shown *s) {
	s->lastmove = s->recharge = s->charging = s->thawed = s->transformed = s->trapping = 0;
	s->locked = s->wrapped = s->fresh = s->converted = 0;
	memset(s->mimic, 0, sizeof s->mimic);
}

// Reads the engine's log of one update and notes what each side showed. View in fast_env.py
// applies the same rules to Showdown's messages.
static void watch(Env *e, const uint8_t *p) {
	for (;;) {
		Shown *s = &e->shown[p[1] >> 3 & 1];  // most entries start with whose Pokémon it is
		Shown *foe = &e->shown[~p[1] >> 3 & 1];
		int slot = (p[1] & 7) - 1, arg = p[2];
		switch (*p++) {
		case L_MOVE:
			// A move shows what the Pokémon knows unless something else chose it: Mirror Move,
			// the second turn of a charging move, Transform, Mimic, Struggle, or thawing
			// mid-turn (the Pokémon then uses whatever its side picked last)
			if (p[3] != 1 && !s->charging && !s->transformed && !s->thawed && arg != STRUGGLE &&
			    !(s->mimic[arg >> 6] >> (arg & 63) & 1)) {
				uint8_t *known = s->moves[slot];
				int k = 0;
				while (k < 3 && known[k] && known[k] != arg) k++;
				if (!known[k]) known[k] = arg;
				if (known[k] == arg && s->used[slot][k] < 255) s->used[slot][k]++;
			}
			s->lastmove = arg, s->charging = 0;
			s->fresh = !(p[3] == 1 && p[4] == arg);  // not a later turn of the same move
			s->locked = arg == THRASH || arg == PETALDANCE ? 2 : arg == M_RAGE ? 3 : 0;
			if (arg == BIND || arg == WRAP || arg == FIRESPIN || arg == CLAMP) {
				if (s->fresh) s->trapping = 1;
				s->wrapped = s->fresh ? 1 : s->wrapped + (s->wrapped < 255);
				foe->recharge = 0;  // even a miss spares the target that
			} else {
				s->wrapped = 0;
			}
			p += p[3] == 1 ? 5 : 4;
			break;
		case L_SWITCH:
			if (!s->seen[slot]) s->seen[slot] = ++s->count;
			leave(s);
			p += 8;
			break;
		case L_CANT:
			if (arg == 0) s->asleep[slot]++;            // asleep
			if (arg == 2 || arg == 5) s->charging = 0;  // fully paralysed, or the move is disabled
			if (arg == 2 && s->locked < 3) s->locked = 0;  // that ends Bide and Thrash too
			s->wrapped = 0;
			if (arg == 3 || arg == 4 || arg == 6) s->recharge = 0;  // trapped, flinched, recharged
			p += arg == 5 ? 3 : 2;
			break;
		case L_TURN:
			for (int i = 0; i < 2; i++) {
				e->shown[i].thawed = 0;
				e->shown[i].charging &= 1;  // the move did not come out: it hurt itself
				if (e->shown[i].trapping && e->shown[i].trapping < 255) e->shown[i].trapping++;
			}
			p += 2;
			break;
		case L_DAMAGE:
			if (p[6] == 3) {  // it hurt itself in confusion: that ends all but Rage
				if (s->locked < 3) s->locked = 0;
				s->wrapped = 0;
			}
			p += 7;
			break;
		case L_HEAL: p += p[6] == 2 ? 8 : 7; break;
		case L_STATUS:
			if (arg & SLP) s->asleep[slot] = s->recharge = 0;
			p += p[2] == 2 ? 4 : 3;
			break;
		case L_CURESTATUS:
			s->asleep[slot] = 0;
			if (arg & FRZ) s->thawed = 1;
			p += 3;
			break;
		case L_PREPARE: s->charging = 1, p += 2; break;
		case L_MUSTRECHARGE: s->recharge = 1, p += 1; break;
		case L_START:
			if (arg == 11) s->mimic[p[2] >> 6] |= 1ull << (p[2] & 63);  // Mimic copied p[2]
			if (arg == 0) s->locked = 1;                    // Bide
			if (arg == 2 && s->locked == 2) s->locked = 0;  // Thrash ends in confusion
			if (arg == 9) s->converted = 1;                 // Conversion
			p += arg == 9 ? 4 : arg >= 10 ? 3 : 2;
			break;
		case L_TRANSFORM: s->transformed = 1, s->converted = foe->converted, p += 2; break;
		case L_ACTIVATE:
			// confused: unless the move comes out now, the Pokémon hurt itself and lost it.
			// The log does not always say which (not when the Pokémon has a Substitute)
			if (arg == 1 && s->charging) s->charging = 2;
			p += arg == 15 ? 3 : 2;
			break;
		case L_END:
			if ((arg == 2 || arg == 23) && s->locked == 1) s->locked = 0;  // Bide is over
			// Rage only locks once it lands, and not when it breaks a Substitute
			if (arg == 3 && foe->locked == 3 && foe->fresh) foe->locked = 0;
			p += 2;
			break;
		case L_IMMUNE:
			if (foe->locked == 3 && foe->fresh) foe->locked = 0;
			p += 2;
			break;
		case L_MISS:
			if (s->locked == 3 && s->fresh) s->locked = 0;
			s->wrapped = 0;
			p += 1;
			break;
		case L_BOOST: p += 3; break;
		case L_FAIL: case L_HITCOUNT: p += 2; break;
		case L_FAINT: case L_WIN: case L_CRIT: case L_SUPEREFFECTIVE: case L_RESISTED: p += 1; break;
		case L_LASTSTILL: case L_LASTMISS: case L_TIE: case L_CLEARALLBOOST:
		case L_FIELDACTIVATE: case L_OHKO: break;
		default: return;  // L_NONE ends the log
		}
	}
}

static pkmn_result update(Env *e, pkmn_choice c1, pkmn_choice c2) {
	// The longest log takes Metronome and Mirror Move calling each other: 289 bytes.
	// watch() reads just past the end
	uint8_t log[328] = {0};
	pkmn_gen1_log_options to = {log, 320};
	pkmn_gen1_battle_options options;
	pkmn_gen1_battle_options_set(&options, &to, NULL, NULL);
	pkmn_result result = pkmn_gen1_battle_update(&e->battle, c1, c2, &options);
	watch(e, log);
	e->kind[0] = pkmn_result_p1(result), e->kind[1] = pkmn_result_p2(result);
	return result;
}

// Sends out both leads of the battle already in e->battle.
void fe_start(Env *e) {
	memset(e->shown, 0, sizeof e->shown);
	update(e, 0, 0);
}

static void reset(Env *e) {
	int ditto = 0;
	uint8_t *b = e->battle.bytes;
	memset(b, 0, sizeof e->battle);
	for (int p = 0; p < 2; p++) {
		uint8_t *side = b + SIDE * p;
		if (!TEAM_COUNT) {
			team(e, side, &ditto);
			continue;
		}
		memcpy(side, TEAMS + 144 * rnd(e, TEAM_COUNT), 144);
		for (int i = 0; i < 6 && side[24 * i + SPECIES_AT]; i++) side[ORDER_AT + i] = i + 1;
	}
	for (int i = 0; i < 8; i++) b[SEED_AT + i] = rnd(e, 256);
	fe_start(e);
}

// The HP Showdown shows an opponent: a percentage rounded up, but never 100 unless full
static int percent(int hp, int max) {
	int shown = (100 * hp + max - 1) / max;
	return shown == 100 && hp < max ? 99 : shown;
}

static int nibble(int x) { return x & 8 ? (x & 15) - 16 : x & 15; }

// The legal choices of player p as actions: 0-3 pick the request's move slot, 4-9 switch to a
// team slot. Returns whether Showdown's request would list the moves' PP.
static int actions(Env *e, int p, uint8_t *mask) {
	const uint8_t *side = e->battle.bytes + SIDE * p, *foe = e->battle.bytes + SIDE * (p ^ 1);
	const uint8_t *moves = side + ACTIVE_AT + ACTIVE_MOVES;
	uint8_t *choice = e->choice[p];
	pkmn_choice legal[16], forced = 0;
	int n = pkmn_gen1_battle_choices(&e->battle, p, e->kind[p], legal, 16), picks = 0;
	uint64_t mine, theirs;
	memset(choice, 0, ACTIONS);
	for (int i = 0; i < n; i++) {
		int kind = legal[i] & 3, data = legal[i] >> 2;
		// "move 0" is Showdown's lone Struggle button
		if (kind == PKMN_CHOICE_MOVE) choice[data ? data - 1 : 0] = forced = legal[i], picks |= data;
		if (kind == PKMN_CHOICE_SWITCH) choice[4 + side[ORDER_AT + data - 1] - 1] = legal[i];
	}
	memcpy(&mine, side + ACTIVE_AT + VOLATILES_AT, 8);
	memcpy(&theirs, foe + ACTIVE_AT + VOLATILES_AT, 8);
	// The engine offers "move 1" alone, and Showdown one button without PP, when the Pokémon is
	// asleep or frozen (Fight) or locked into a move
	if ((side[24 * (side[ORDER_AT] - 1) + STATUS_AT] & (SLP | FRZ)) ||
	    (mine & (RECHARGING | RAGE | THRASHING | IS_CHARGING | BIDE))) {
		picks = 0;
	} else if (forced && ((mine | theirs) & BINDING)) {
		// Trapping moves are the same for one turn. How long they last is hidden, so from the
		// second turn on Showdown lists every move to both players, and plays the forced one
		// whichever they pick
		int disabled = mine >> 56 & 7;
		picks = 0;
		if (e->shown[mine & BINDING ? p : p ^ 1].trapping > 2) {
			for (int k = 0; k < 4; k++) {
				picks |= moves[2 * k] && moves[2 * k + 1] && disabled != k + 1 ? 1 << k : 0;
			}
			for (int k = 0; picks && k < 4; k++) choice[k] = picks >> k & 1 ? forced : 0;
		}
	}
	for (int a = 0; a < ACTIONS; a++) mask[a] = choice[a] != 0;
	return picks != 0;
}

static void observe(Env *e, int16_t *obs, uint8_t *mask) {
	memset(obs, 0, 2 * TOKENS * FEATURES * sizeof *obs);
	for (int p = 0; p < 2; p++, obs += TOKENS * FEATURES, mask += ACTIONS) {
		int pp = actions(e, p, mask);
		for (int theirs = 0; theirs < 2; theirs++) {
			const uint8_t *side = e->battle.bytes + SIDE * (p ^ theirs);
			const uint8_t *active = side + ACTIVE_AT;
			const Shown *s = &e->shown[p ^ theirs];
			uint64_t v;
			memcpy(&v, active + VOLATILES_AT, 8);
			for (int i = 0; i < 6; i++) {
				const uint8_t *mon = side + 24 * i;
				int hp = u16(mon + CUR_HP), max = u16(mon + STATS), status = mon[STATUS_AT];
				int out = hp && side[ORDER_AT] == i + 1;  // in battle
				if (!mon[SPECIES_AT] || (theirs && !s->seen[i])) continue;
				int16_t *t = obs + FEATURES * (theirs ? 6 + s->seen[i] - 1 : i);
				t[SPECIES] = mon[SPECIES_AT], t[LEVEL] = mon[LEVEL_AT], t[ACTIVE] = out;
				t[HP] = theirs ? percent(hp, max) : hp, t[MAXHP] = theirs ? 100 : max;
				for (int k = 0; k < 4; k++) {
					const uint8_t *moves = out ? active + ACTIVE_MOVES : mon + MOVES;
					t[MOVE + k] = theirs ? s->moves[i][k] : moves[2 * k];
					for (int j = 0; j < 4; j++) {
						if (t[MOVE + k] && s->moves[i][j] == t[MOVE + k]) t[USED + k] = s->used[i][j];
					}
					if (!theirs) t[STAT + k] = u16(mon + STATS + 2 + 2 * k);
					if (!theirs && out && pp) t[PP + k] = moves[2 * k + 1];
				}
				if (!hp) {
					t[STATUS] = 7;
					continue;
				}
				t[STATUS] = status & SLP ? 1 : status & PSN ? (status & EXT ? 6 : 2) :
				            status & BRN ? 3 : status & FRZ ? 4 : status & PAR ? 5 : 0;
				t[ASLEEP] = s->asleep[i], t[RESTING] = (status & SLP) && (status & EXT);
				if (!out) continue;
				for (int k = 0; k < 6; k++) {
					t[BOOST + k] = nibble(active[BOOSTS_AT + k / 2] >> 4 * (k & 1));
				}
				t[CONFUSED] = !!(v & CONFUSION), t[SUBSTITUTE] = !!(v & HAS_SUBSTITUTE);
				t[REFLECT] = !!(v & HAS_REFLECT), t[LIGHTSCREEN] = !!(v & HAS_LIGHTSCREEN);
				t[RECHARGE] = s->recharge, t[CHARGING] = s->charging & 1;
				t[FORM] = active[FORM_AT], t[LASTMOVE] = s->lastmove;
				t[LEECHSEED] = !!(v & SEEDED), t[MIST] = !!(v & HAS_MIST);
				t[FOCUSENERGY] = !!(v & HAS_FOCUSENERGY);
				t[TOXIC] = v & HAS_TOXIC ? 1 + (int)(v >> 59) : 0;
				t[DISABLED] = active[DISABLED_AT];
				t[LOCKED] = s->locked, t[TRAPPING] = s->wrapped;
				t[CONVERTED] = s->converted ? 1 + active[NOW_TYPES_AT] : 0;
			}
		}
	}
}

void fe_observe(Env *e, int n, int16_t *obs, uint8_t *mask) {
	for (int i = 0; i < n; i++, obs += 2 * TOKENS * FEATURES, mask += 2 * ACTIONS) {
		observe(e + i, obs, mask);
	}
}

void fe_reset(Env *e, int n, int16_t *obs, uint8_t *mask) {
	for (int i = 0; i < n; i++) reset(e + i);
	fe_observe(e, n, obs, mask);
}

// Plays one update in every battle. action is [n][2]; an action that is not allowed becomes
// the first one that is. result is the engine's: 0 still going, 1 player 0 won, 2 player 1
// won, 3 tie, 4 error. With restart, a finished battle is replaced by a new one; without, it
// is left alone from then on, and so is a battle that never started.
void fe_step(Env *e, int n, const uint8_t *action, int16_t *obs, uint8_t *mask, uint8_t *result,
             int restart) {
	for (int i = 0; i < n; i++) {
		pkmn_choice c[2] = {0, 0};
		if (!e[i].kind[0] && !e[i].kind[1]) continue;  // nobody has a choice to make
		for (int p = 0; p < 2; p++) {
			int a = action[2 * i + p];
			if (a < ACTIONS) c[p] = e[i].choice[p][a];
			for (a = 0; !c[p] && a < ACTIONS; a++) c[p] = e[i].choice[p][a];
		}
		result[i] = pkmn_result_type(update(e + i, c[0], c[1]));
		if (result[i] && restart) reset(e + i);
	}
	fe_observe(e, n, obs, mask);
}
