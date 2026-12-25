// Which stage draws which runtime mini-game on the shared screen and the console (host/ArenaStage.tsx), and in a
// demonstration of it (host/Demo.tsx). A new game's stage goes here (its phone card: player/GameScreen.tsx ARENA_CARDS).
import type { ComponentType } from 'react';
import { GremlinStage } from './GremlinStage';
import { RingTossStage } from './RingTossStage';
import { ConveyorStage } from './ConveyorStage';
import { RobotStage } from './RobotStage';
import { MechaStage } from './MechaStage';
import { TowerProtoStage } from './TowerProtoStage';
import { SnowcrossStage } from './SnowcrossStage';
import { WorkshopStage } from './WorkshopStage';

export const STAGES: Record<string, ComponentType> = {
  pass_the_gremlin: GremlinStage,
  reindeer_ring_toss: RingTossStage,
  gift_conveyor: ConveyorStage,
  nutcracker_knockout: RobotStage,
  mecha_santa: MechaStage,
  elf_tower_wars: TowerProtoStage,
  north_pole_snowboard_cross: SnowcrossStage,
  toy_workshop: WorkshopStage,
};
