// Showdown's half of parity.py. Plays seeded Gen 1 battles in the Showdown clone and prints one
// JSON line per game: the teams, then for every update both choices, the battle log, both
// requests, the state and the random seed.
//   node parity.js <first game> <games> [--stress] [--ou] [--any]
//   node parity.js teams <battles>     how often the team builder picks each Pokémon and set
'use strict';
const SD = __dirname + '/pokemon-showdown/dist/sim';
const { Battle } = require(SD + '/battle');
const { Teams } = require(SD + '/teams');
const { PRNG } = require(SD + '/prng');
const { Dex } = require(SD + '/dex');
const OU = process.argv.includes('--ou'), ANY = process.argv.includes('--any');
const FORMAT = OU ? 'gen1ou' : 'gen1randombattle';

// A small generator for the players' choices and for seeds, separate from the battle's own.
function mulberry(a) {
	return () => {
		a = (a + 0x6D2B79F5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

// Every seed is drawn from it. Showdown's generator keeps two seeds that differ by a constant in
// step, so teams seeded [g, 1, 2, 3] and [g, 4, 5, 6] would not be independent.
const newSeed = random => [0, 0, 0, 0].map(() => Math.floor(random() * 65536));

// Showdown also uses its random numbers to break ties that have no meaning in the game, like the
// order two handlers run in, and the engine does not. Give those draws their own generator: the
// games are just as random, and the main generator can be compared with the engine's draw by draw.
function splitStreams(battle, seed) {
	const side = new PRNG(seed);
	const sort = battle.speedSort, queueSort = battle.queue.sort, insert = battle.queue.insertChoice;
	let main = false;
	const aside = (fn, self, args) => {
		const prng = battle.prng;
		battle.prng = side;
		try { return fn.apply(self, args); } finally { battle.prng = prng; }
	};
	battle.speedSort = function (...a) { return main ? sort.apply(this, a) : aside(sort, this, a); };
	battle.queue.sort = function (...a) {
		main = true;
		try { return queueSort.apply(this, a); } finally { main = false; }
	};
	battle.queue.insertChoice = function (...a) { return aside(insert, this, a); };
}

function legal(side) {
	const r = side.activeRequest;
	if (!r || r.wait) return [];
	const switches = [];
	r.side.pokemon.forEach((p, i) => {
		if (!p.active && !p.condition.endsWith(' fnt')) switches.push('switch ' + (i + 1));
	});
	if (r.forceSwitch) return switches;
	const moves = [];
	r.active[0].moves.forEach((m, i) => { if (!m.disabled) moves.push('move ' + (i + 1)); });
	return r.active[0].trapped ? moves : moves.concat(switches);
}

// The state the engine also keeps, in team order.
function snapshot(battle) {
	return battle.sides.map(side => {
		const a = side.active[0];
		return {
			order: side.pokemon.map(p => side.team.indexOf(p.set)),
			pokemon: side.team.map(set => {
				const p = side.pokemon.find(q => q.set === set);
				return [p.hp, p.status, p.baseMoveSlots.map(m => m.pp)];
			}),
			moves: a.moveSlots.map(m => [m.id, m.pp]),
			boosts: ['atk', 'def', 'spe', 'spa', 'accuracy', 'evasion'].map(b => a.boosts[b]),
			stats: a.modifiedStats && ['atk', 'def', 'spe', 'spa'].map(s => a.modifiedStats[s]),
			volatiles: Object.keys(a.volatiles), species: a.species.id, transformed: !!a.transformed,
		};
	});
}

const team = side => side.pokemon.map(p => ({
	species: p.species.id, level: p.level, types: p.types, status: p.status,
	stats: [p.maxhp, ...['atk', 'def', 'spe', 'spa'].map(s => p.storedStats[s])],
	moves: p.baseMoveSlots.map(m => [m.id, m.pp]),
}));

// --stress: teams of three built around the rare interactions, so that they come up all the time.
// A recipe is [moves player 1 must have, moves player 2 must have, options]. `frozen` starts
// player 2's bench frozen, `passive` has player 2 switch rather than pick a move, and `late`
// starts at turn 990, just before the turn limit.
const has = (...moves) => set => moves.some(m => set.moves.includes(m));
const SLEEP = ['spore', 'sleeppowder', 'hypnosis', 'lovelykiss', 'sing'];
const FIRE = ['fireblast', 'flamethrower'];
const RECIPES = [
	[[has('transform')], [has('mirrormove')]],
	[[has('mirrormove')], [has('mimic')]],
	[[has('counter')], [has('counter')]],
	[[has('counter'), has(...SLEEP)], [has('counter'), has('quickattack')]],
	[[has('transform')], [has('counter')]],
	[[has(...FIRE)], [has('counter', 'quickattack', 'hyperbeam', 'skyattack')], { frozen: true }],
	[[has(...FIRE)], [], { frozen: true, passive: true }],
	[[has('transform')], [has('transform')]],
	[[has('mirrormove')], [has('skyattack', 'hyperbeam')]],
	[[has('mimic')], [has('mimic')]],
	[[has('transform')], [has('mimic')]],
	[[has('mirrormove')], [has('substitute')]],
	[[has('mirrormove')], [has('mirrormove')]],
	[[has('counter')], [has('rest')]],
	[[has('transform'), has('mirrormove')], [has('transform'), has('counter')]],
	[[has(...FIRE), has('blizzard', 'icebeam')], [has('mirrormove'), has('mimic')], { frozen: true }],
	[[has('hyperbeam')], [has('stomp', 'rollingkick', 'lowkick'), has(...SLEEP)]],
	[[has('skyattack')], [has('thunderwave', 'glare', 'stunspore', 'bodyslam'), has('confuseray')]],
	[[], [], { late: true, passive: true }],
];

function stressTeam(generator, wanted, random) {
	const pool = Object.keys(generator.randomData), team = [];
	const draw = ok => {
		for (;;) {
			const set = generator.randomSet(pool[Math.floor(random() * pool.length)]);
			if (ok(set) && !team.some(t => t.species === set.species)) return team.push(set);
		}
	};
	for (const ok of wanted) draw(ok);
	while (team.length < 3) draw(() => true);
	return team.sort(() => random() - 0.5);
}

// --ou: what a Gen 1 OU battle can hold. Six Pokémon at level 100 with full stats, each with any
// four moves it can learn and OU allows.
const dex = Dex.mod('gen1'), rules = Dex.formats.getRuleTable(Dex.formats.get('gen1ou'));
const OU_POOL = !OU ? [] : dex.species.all().filter(s => s.num >= 1 && s.num <= 151 && !s.forme)
	.filter(s => ANY || !rules.isBannedSpecies(s)).map(species => {
		const moves = new Set();
		for (const { learnset } of dex.species.getFullLearnset(species.id)) {
			for (const [move, sources] of Object.entries(learnset)) {
				const legal = sources.some(source => source[0] === '1') && !rules.isBanned('move:' + move);
				if (legal) moves.add(move);
			}
		}
		return { species: species.name, moves: [...moves] };
	});
// --any: any Pokémon with any moves, banned or not. Both teams draw from the same eight moves, so
// that the same ones keep meeting.
const EVERY = dex.moves.all().filter(m => m.num >= 1 && m.num < 165).map(m => m.id);
const full = value => Object.fromEntries(['hp', 'atk', 'def', 'spa', 'spd', 'spe'].map(s => [s, value]));

function ouTeam(random, few) {
	const pool = [...OU_POOL], team = [];
	const take = list => list.splice(Math.floor(random() * list.length), 1)[0];
	while (team.length < 6) {
		const { species, moves } = take(pool), left = [...(few || moves)], mine = [];
		while (mine.length < 4 && left.length) mine.push(take(left));
		team.push({ name: species, species, moves: mine, level: 100, evs: full(252), ivs: full(30),
			ability: 'No Ability', item: '', gender: false, shiny: false });
	}
	return team;
}

function play(g, stress) {
	const random = mulberry(g * 2654435761 >>> 0);
	const style = g % 3;  // 0: any legal choice, 1: mostly moves, 2: almost always moves
	const generator = Teams.getGenerator('gen1randombattle', newSeed(random));
	const [want1, want2, options = {}] = stress ? RECIPES[g % RECIPES.length] : [];
	const few = ANY && [...EVERY].sort(() => random() - 0.5).slice(0, 8);
	const build = want => OU ? ouTeam(random, few) : stress ? stressTeam(generator, want, random) :
		generator.getTeam();
	const team1 = build(want1);
	generator.setSeed(newSeed(random));
	const team2 = build(want2);
	const seed = newSeed(random);
	const battle = new Battle({ formatid: FORMAT, seed: seed.join(','), strictChoices: true });
	splitStreams(battle, newSeed(random).join(','));

	const pick = side => {
		const all = legal(side);
		const moves = all.filter(c => c[0] === 'm'), switches = all.filter(c => c[0] === 's');
		const any = list => list[Math.floor(random() * list.length)];
		if (!all.length) return 'pass';
		if (options.passive && side.id === 'p2' && switches.length) {
			const fight = side.activeRequest.active && side.activeRequest.active[0].moves[0].id === 'fight';
			return fight && random() < 0.7 ? 'move 1' : any(switches);
		}
		if (!style || !moves.length || !switches.length) return any(all);
		return any(random() < (style === 1 ? 0.8 : 0.97) ? moves : switches);
	};

	const steps = [];
	let choices = ['', ''], teams;
	for (let i = 0; i < 2000 && !battle.ended; i++) {
		if (i === 0) {
			battle.setPlayer('p1', { name: 'A', team: team1 });
			battle.setPlayer('p2', { name: 'B', team: team2 });
			if (options.frozen) {
				for (const p of battle.p2.pokemon.slice(1)) {
					p.status = 'frz';
					p.statusState = battle.initEffectState({ id: 'frz', target: p });
				}
				battle.makeRequest('move');  // so that the first requests show it
			}
			if (options.late) battle.turn = 990;
			teams = battle.sides.map(team);
		} else {
			// Showdown remembers a broken Substitute into later turns, and a Metronome or Mirror
			// Move then calls a move that hits once or an Explosion that spares its user. The
			// engine does not copy that bug, so forget it here to compare everything else.
			for (const side of battle.sides) side.active[0].subFainted = null;
			battle.makeChoices(...choices.map(c => c === 'pass' ? '' : c));
		}
		steps.push({
			choices, log: battle.log.filter(l => !l.startsWith('|t:|')),
			seed: battle.prng.getSeed(), turn: battle.turn, state: snapshot(battle),
			requests: battle.sides.map(s => battle.ended ? null : s.activeRequest),
		});
		battle.log.length = 0;
		choices = battle.sides.map(pick);
	}
	const winner = !battle.ended ? 0 : battle.winner === 'A' ? 1 : battle.winner === 'B' ? 2 : 3;
	return { game: g, seed, winner, teams, steps };
}

function teams(battles) {
	const species = {}, sets = {}, random = mulberry(1);
	const count = (table, key) => { table[key] = (table[key] || 0) + 1; };
	for (let b = 0; b < battles; b++) {
		const generator = Teams.getGenerator(FORMAT, newSeed(random));
		const both = [generator.getTeam()];
		generator.setSeed(newSeed(random));
		both.push(generator.getTeam());
		for (const set of both.flat()) {
			const id = set.species.toLowerCase().replace(/[^a-z0-9]/g, '');
			count(species, id);
			count(sets, id + ':' + [...set.moves].sort().join());
		}
	}
	console.log(JSON.stringify({ species, sets }));
}

(async () => {
	const [first, count] = process.argv.slice(2);
	if (first === 'teams') return teams(+count);
	for (let g = +first; g < +first + +count; g++) {
		// wait for the reader, or Node keeps every game in memory
		const line = JSON.stringify(play(g, process.argv.includes('--stress'))) + '\n';
		if (!process.stdout.write(line)) await new Promise(r => process.stdout.once('drain', r));
	}
})();
